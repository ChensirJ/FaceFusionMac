import AppKit
import CoreImage
import Foundation
import Metal
import MetalKit
import SwiftUI

/// Direct GPU frame sink that bypasses SwiftUI view diffing completely for 60 FPS zero-copy Metal rendering.
final class MetalFrameSink: NSObject, MTKViewDelegate {
    private let device: MTLDevice?
    private let commandQueue: MTLCommandQueue?
    private let ciContext: CIContext?
    private let colorSpace = CGColorSpaceCreateDeviceRGB()

    private let lock = NSLock()
    private var latestImage: CIImage?
    private var drawScheduled = false
    private weak var view: MTKView?

    override init() {
        let dev = MTLCreateSystemDefaultDevice()
        self.device = dev
        self.commandQueue = dev?.makeCommandQueue()
        if let dev {
            self.ciContext = CIContext(mtlDevice: dev, options: [.cacheIntermediates: false])
        } else {
            self.ciContext = nil
        }
        super.init()
    }

    func attach(to mtkView: MTKView) {
        mtkView.device = device
        mtkView.framebufferOnly = false
        mtkView.isPaused = true
        mtkView.enableSetNeedsDisplay = false
        mtkView.colorPixelFormat = .bgra8Unorm
        mtkView.clearColor = MTLClearColor(red: 0.05, green: 0.05, blue: 0.06, alpha: 1.0)
        mtkView.delegate = self
        self.view = mtkView
    }

    func submit(_ image: CIImage?) {
        lock.lock()
        latestImage = image
        let shouldSchedule = !drawScheduled
        drawScheduled = true
        lock.unlock()
        if shouldSchedule {
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                self.lock.lock()
                self.drawScheduled = false
                self.lock.unlock()
                self.view?.draw()
            }
        }
    }

    func clear() {
        submit(nil)
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        view.draw()
    }

    func draw(in view: MTKView) {
        guard let drawable = view.currentDrawable,
              let commandQueue,
              let ciContext,
              let cmdBuf = commandQueue.makeCommandBuffer()
        else { return }

        lock.lock()
        let img = latestImage
        lock.unlock()

        let drawableSize = view.drawableSize
        guard drawableSize.width > 0, drawableSize.height > 0 else { return }
        let bounds = CGRect(origin: .zero, size: drawableSize)

        let renderImage: CIImage
        if let img, img.extent.width > 0, img.extent.height > 0 {
            // Normalize origin to (0, 0) and aspect-fit center inside drawable
            let normalized = img.transformed(by: CGAffineTransform(
                translationX: -img.extent.origin.x,
                y: -img.extent.origin.y
            ))
            let scaleX = drawableSize.width / normalized.extent.width
            let scaleY = drawableSize.height / normalized.extent.height
            let scale = min(scaleX, scaleY)
            let scaledW = normalized.extent.width * scale
            let scaledH = normalized.extent.height * scale
            let dx = (drawableSize.width - scaledW) * 0.5
            let dy = (drawableSize.height - scaledH) * 0.5

            let fitted = normalized.transformed(
                by: CGAffineTransform(scaleX: scale, y: scale)
                    .concatenating(CGAffineTransform(translationX: dx, y: dy))
            )
            let bg = CIImage(color: CIColor(red: 0.05, green: 0.05, blue: 0.06, alpha: 1.0)).cropped(to: bounds)
            renderImage = fitted.composited(over: bg)
        } else {
            renderImage = CIImage(color: CIColor(red: 0.05, green: 0.05, blue: 0.06, alpha: 1.0)).cropped(to: bounds)
        }

        ciContext.render(
            renderImage,
            to: drawable.texture,
            commandBuffer: cmdBuf,
            bounds: bounds,
            colorSpace: colorSpace
        )
        cmdBuf.present(drawable)
        cmdBuf.commit()
    }
}

struct MetalPreviewView: NSViewRepresentable {
    let sink: MetalFrameSink

    func makeNSView(context: Context) -> MTKView {
        let view = MTKView()
        sink.attach(to: view)
        return view
    }

    func updateNSView(_ nsView: MTKView, context: Context) {
        // Drawing is driven directly by MetalFrameSink.submit() with zero SwiftUI overhead
    }
}
