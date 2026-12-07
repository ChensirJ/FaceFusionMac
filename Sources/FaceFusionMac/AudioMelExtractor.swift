import AVFoundation
import Accelerate
import CoreML
import Foundation

/// Native macOS Audio -> 80-band Mel-Spectrogram extractor for Wav2Lip 96.
/// Matches FaceFusion's `audio.py` exact parameters:
/// - 16 kHz mono PCM (via AVAssetReader, supports MP3 / WAV / M4A / MP4 / MOV)
/// - STFT: nfft=800, hop=200 (80 mel frames/sec), Hann window
/// - 80 triangular mel filters between 55 Hz and 7600 Hz
final class AudioMelExtractor {
    private let sampleRate: Double = 16000.0
    private let nfft = 800
    private let hop = 200
    private let melBands = 80
    private let freqBins = 401 // nfft / 2 + 1
    private let melFilterBank: [[Float]] // [80][401]
    private let hannWindow: [Float]

    init() {
        // Precompute Hann window
        var win = [Float](repeating: 0, count: 800)
        for i in 0..<800 {
            win[i] = 0.5 * (1.0 - cos(2.0 * Float.pi * Float(i) / Float(800)))
        }
        self.hannWindow = win

        // Precompute 80 triangular Mel filter banks (55 Hz .. 7600 Hz)
        func hzToMel(_ hz: Double) -> Double { 2595.0 * log10(1.0 + hz / 700.0) }
        func melToHz(_ mel: Double) -> Double { 700.0 * (pow(10.0, mel / 2595.0) - 1.0) }

        let melMin = hzToMel(55.0)
        let melMax = hzToMel(7600.0)
        var indices = [Int](repeating: 0, count: 82)
        for i in 0..<82 {
            let m = melMin + (melMax - melMin) * Double(i) / 81.0
            let hz = melToHz(m)
            indices[i] = min(400, max(0, Int(floor(801.0 * hz / 16000.0))))
        }

        var bank = [[Float]](repeating: [Float](repeating: 0, count: 401), count: 80)
        for band in 0..<80 {
            let left = indices[band]
            let center = max(left + 1, indices[band + 1])
            let right = max(center + 1, indices[band + 2])
            for k in left..<center where k < 401 {
                bank[band][k] = Float(k - left) / Float(center - left)
            }
            if center < 401 {
                bank[band][center] = 1.0
            }
            for k in (center + 1)..<right where k < 401 {
                bank[band][k] = Float(right - k) / Float(right - center)
            }
        }
        self.melFilterBank = bank
    }

    /// Extract full Mel-Spectrogram `[melBands][numFrames]` from any audio or video URL.
    func extractMelSpectrogram(from url: URL) throws -> [[Float]] {
        let samples = try decodeMono16kPCM(from: url)
        guard samples.count >= nfft else {
            return [[Float]](repeating: [Float](repeating: 1e-5, count: 16), count: melBands)
        }

        let numFrames = max(1, (samples.count - nfft) / hop + 1)
        var melSpec = [[Float]](repeating: [Float](repeating: 0, count: numFrames), count: melBands)

        // Use radix-2 FFT of size 1024 (zero-padded from 800) via vDSP for blazing Apple Silicon speed
        let fftLen = 1024
        let log2n = vDSP_Length(10) // 2^10 = 1024
        guard let fftSetup = vDSP_create_fftsetup(log2n, FFTRadix(kFFTRadix2)) else {
            return melSpec
        }
        defer { vDSP_destroy_fftsetup(fftSetup) }

        var realBuf = [Float](repeating: 0, count: fftLen / 2)
        var imagBuf = [Float](repeating: 0, count: fftLen / 2)
        var frameBuf = [Float](repeating: 0, count: fftLen)
        var mags = [Float](repeating: 0, count: freqBins)
        let normScale: Float = 1.0 / Float(nfft)

        for f in 0..<numFrames {
            let offset = f * hop
            for i in 0..<nfft {
                frameBuf[i] = samples[offset + i] * hannWindow[i]
            }
            for i in nfft..<fftLen {
                frameBuf[i] = 0
            }

            // Pack real signal into split complex
            realBuf.withUnsafeMutableBufferPointer { rPtr in
                imagBuf.withUnsafeMutableBufferPointer { iPtr in
                    var split = DSPSplitComplex(realp: rPtr.baseAddress!, imagp: iPtr.baseAddress!)
                    frameBuf.withUnsafeBytes { raw in
                        let complexPtr = raw.bindMemory(to: DSPComplex.self)
                        vDSP_ctoz(complexPtr.baseAddress!, 2, &split, 1, vDSP_Length(fftLen / 2))
                    }
                    vDSP_fft_zrip(fftSetup, &split, 1, log2n, FFTDirection(FFT_FORWARD))

                    // Map 1024-pt FFT bins to 401 bins corresponding to 800-pt STFT
                    for b in 0..<freqBins {
                        let k = min(fftLen / 2 - 1, Int(round(Double(b) * Double(fftLen) / Double(nfft))))
                        let re = split.realp[k]
                        let im = split.imagp[k]
                        mags[b] = sqrt(re * re + im * im) * normScale
                    }
                }
            }

            // Apply 80 Mel filters
            for band in 0..<melBands {
                var sum: Float = 0
                let weights = melFilterBank[band]
                vDSP_dotpr(weights, 1, mags, 1, &sum, vDSP_Length(freqBins))
                melSpec[band][f] = sum
            }
        }
        return melSpec
    }

    /// Build a `[1, 1, 80, 16]` MLMultiArray for Wav2Lip at the given timestamp (seconds).
    static func makeWav2LipAudioTensor(
        melSpec: [[Float]],
        timeSeconds: Double,
        weight: Float = 0.5
    ) -> MLMultiArray? {
        guard let arr = try? MLMultiArray(shape: [1, 1, 80, 16], dataType: .float32) else { return nil }
        let ptr = arr.dataPointer.assumingMemoryBound(to: Float.self)
        let totalFrames = melSpec.first?.count ?? 0
        let startIdx = max(0, Int(timeSeconds * 80.0) - 8)
        let minVal: Float = 1e-5
        let scale: Float = weight * 2.0

        for band in 0..<80 {
            let row = melSpec[band]
            for t in 0..<16 {
                let idx = startIdx + t
                let raw: Float = (idx < totalFrames) ? row[idx] : minVal
                let clamped = max(minVal, raw)
                let logVal = min(max(log10(clamped) * 1.6 + 3.2, -4.0), 4.0)
                ptr[band * 16 + t] = logVal * scale
            }
        }
        return arr
    }

    private func decodeMono16kPCM(from url: URL) throws -> [Float] {
        let asset = AVURLAsset(url: url)
        guard let track = asset.tracks(withMediaType: .audio).first else {
            throw NSError(domain: "AudioMelExtractor", code: -1, userInfo: [
                NSLocalizedDescriptionKey: "所选文件中未找到音轨"
            ])
        }
        let reader = try AVAssetReader(asset: asset)
        let settings: [String: Any] = [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: sampleRate,
            AVNumberOfChannelsKey: 1,
            AVLinearPCMBitDepthKey: 32,
            AVLinearPCMIsFloatKey: true,
            AVLinearPCMIsBigEndianKey: false,
            AVLinearPCMIsNonInterleaved: false
        ]
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: settings)
        reader.add(output)
        guard reader.startReading() else {
            throw NSError(domain: "AudioMelExtractor", code: -2, userInfo: [
                NSLocalizedDescriptionKey: "音频解码启动失败"
            ])
        }

        var pcm: [Float] = []
        while let sampleBuffer = output.copyNextSampleBuffer() {
            guard let blockBuffer = CMSampleBufferGetDataBuffer(sampleBuffer) else { continue }
            let length = CMBlockBufferGetDataLength(blockBuffer)
            var data = Data(count: length)
            data.withUnsafeMutableBytes { ptr in
                if let base = ptr.baseAddress {
                    CMBlockBufferCopyDataBytes(blockBuffer, atOffset: 0, dataLength: length, destination: base)
                }
            }
            let count = length / MemoryLayout<Float>.size
            data.withUnsafeBytes { raw in
                let floats = raw.bindMemory(to: Float.self)
                pcm.append(contentsOf: floats.prefix(count))
            }
        }
        return pcm
    }
}
