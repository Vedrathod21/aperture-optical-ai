import { useEffect, useRef, useState } from "react";

interface DrawPadProps {
  onPredict: (pixels: number[]) => void;
  busy?: boolean;
}

export function DrawPad({ onPredict, busy = false }: DrawPadProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const drawingRef = useRef(false);
  const [hasInk, setHasInk] = useState(false);
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  useEffect(() => {
    clearCanvas();
    return () => {
      stopCamera();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  function clearCanvas() {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.fillStyle = "#000000";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    setHasInk(false);
  }

  function getPos(e: React.PointerEvent<HTMLCanvasElement>) {
    const canvas = canvasRef.current!;
    const rect = canvas.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / rect.width) * canvas.width,
      y: ((e.clientY - rect.top) / rect.height) * canvas.height,
    };
  }

  function handlePointerDown(e: React.PointerEvent<HTMLCanvasElement>) {
    e.currentTarget.setPointerCapture(e.pointerId);
    drawingRef.current = true;
    const ctx = canvasRef.current?.getContext("2d");
    if (!ctx) return;
    const { x, y } = getPos(e);
    ctx.fillStyle = "#ffffff";
    ctx.beginPath();
    ctx.arc(x, y, 10, 0, Math.PI * 2);
    ctx.fill();
    setHasInk(true);
  }

  function handlePointerMove(e: React.PointerEvent<HTMLCanvasElement>) {
    if (!drawingRef.current) return;
    const ctx = canvasRef.current?.getContext("2d");
    if (!ctx) return;
    const { x, y } = getPos(e);
    ctx.fillStyle = "#ffffff";
    ctx.beginPath();
    ctx.arc(x, y, 10, 0, Math.PI * 2);
    ctx.fill();
  }

  function handlePointerUp() {
    drawingRef.current = false;
  }

  function sampleTo28x28(): number[] {
    const canvas = canvasRef.current!;
    const off = document.createElement("canvas");
    off.width = 28;
    off.height = 28;
    const octx = off.getContext("2d")!;
    octx.drawImage(canvas, 0, 0, 28, 28);
    const data = octx.getImageData(0, 0, 28, 28).data;
    const pixels: number[] = new Array(784);
    let maxVal = 0;
    for (let i = 0; i < 784; i++) {
      const lum = (data[i * 4] * 0.299 + data[i * 4 + 1] * 0.587 + data[i * 4 + 2] * 0.114) / 255;
      pixels[i] = lum;
      if (lum > maxVal) maxVal = lum;
    }
    if (maxVal > 0.05) {
      for (let i = 0; i < 784; i++) pixels[i] /= maxVal;
    }
    return pixels;
  }

  async function toggleCamera() {
    setCameraError(null);
    if (cameraActive) {
      stopCamera();
      return;
    }
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("Camera access is not available in this browser.");
      }
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment", width: 224, height: 224 },
      });
      streamRef.current = stream;
      setCameraActive(true);
      requestAnimationFrame(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          void videoRef.current.play();
        }
      });
    } catch (err) {
      setCameraError(err instanceof Error ? err.message : "Could not access camera.");
    }
  }

  function stopCamera() {
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    setCameraActive(false);
  }

  function captureCameraFrame() {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const vw = video.videoWidth || 224;
    const vh = video.videoHeight || 224;
    const side = Math.min(vw, vh);
    const sx = (vw - side) / 2;
    const sy = (vh - side) / 2;

    ctx.drawImage(video, sx, sy, side, side, 0, 0, canvas.width, canvas.height);
    // High-contrast grayscale conversion for sensor input
    const img = ctx.getImageData(0, 0, canvas.width, canvas.height);
    for (let i = 0; i < img.data.length; i += 4) {
      const lum = img.data[i] * 0.299 + img.data[i + 1] * 0.587 + img.data[i + 2] * 0.114;
      img.data[i] = lum;
      img.data[i + 1] = lum;
      img.data[i + 2] = lum;
    }
    ctx.putImageData(img, 0, 0);
    setHasInk(true);
    stopCamera();
    onPredict(sampleTo28x28());
  }

  function handleUploadFile(e: React.ChangeEvent<HTMLInputElement>) {
    setCameraError(null);
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;

    const allowed = new Set(["image/png", "image/jpeg", "image/webp"]);
    if (!allowed.has(file.type)) {
      setCameraError("Unsupported file type. Upload PNG, JPEG, or WebP.");
      return;
    }
    if (file.size > 5 * 1024 * 1024) {
      setCameraError("Image exceeds 5 MB limit.");
      return;
    }

    const objectUrl = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      try {
        const canvas = canvasRef.current;
        const ctx = canvas?.getContext("2d");
        if (!canvas || !ctx) return;

        const iw = img.naturalWidth || img.width;
        const ih = img.naturalHeight || img.height;
        const side = Math.min(iw, ih);
        const sx = (iw - side) / 2;
        const sy = (ih - side) / 2;

        ctx.fillStyle = "#000000";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(img, sx, sy, side, side, 0, 0, canvas.width, canvas.height);

        const data = ctx.getImageData(0, 0, canvas.width, canvas.height);
        for (let i = 0; i < data.data.length; i += 4) {
          const lum = data.data[i] * 0.299 + data.data[i + 1] * 0.587 + data.data[i + 2] * 0.114;
          data.data[i] = lum;
          data.data[i + 1] = lum;
          data.data[i + 2] = lum;
        }
        ctx.putImageData(data, 0, 0);
        setHasInk(true);
        onPredict(sampleTo28x28());
      } catch {
        setCameraError("Failed to decode image safely.");
      } finally {
        URL.revokeObjectURL(objectUrl);
      }
    };
    img.onerror = () => {
      URL.revokeObjectURL(objectUrl);
      setCameraError("Could not decode uploaded image.");
    };
    img.src = objectUrl;
  }

  return (
    <div className="space-y-3">
      <div className="relative w-[196px] h-[196px] border border-[#2E3A4D] bg-black">
        <canvas
          ref={canvasRef}
          width={196}
          height={196}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
          className={`w-full h-full touch-none cursor-crosshair block ${cameraActive ? "hidden" : ""}`}
        />
        {cameraActive && (
          <video
            ref={videoRef}
            playsInline
            muted
            className="w-full h-full object-cover"
          />
        )}
      </div>

      {cameraError && (
        <p className="text-xs text-amber-400 max-w-[196px]">{cameraError}</p>
      )}

      <div className="flex flex-wrap gap-2">
        {!cameraActive ? (
          <>
            <button
              type="button"
              disabled={busy || !hasInk}
              onClick={() => onPredict(sampleTo28x28())}
              className="px-3 py-1.5 text-xs font-medium cd-btn-metallic disabled:opacity-40 whitespace-nowrap"
            >
              {busy ? "Encoding..." : "Encode & Predict"}
            </button>
            <button
              type="button"
              onClick={clearCanvas}
              className="px-3 py-1.5 text-xs border border-[#2E3A4D] bg-[#080F1D] text-[#D9E0E8] hover:border-[#AAB7C8] whitespace-nowrap"
            >
              Clear
            </button>
            <button
              type="button"
              onClick={() => void toggleCamera()}
              className="px-3 py-1.5 text-xs border border-[#2E3A4D] bg-[#080F1D] text-[#D9E0E8] hover:border-[#AAB7C8] whitespace-nowrap"
            >
              Use Camera
            </button>
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="px-3 py-1.5 text-xs border border-[#2E3A4D] bg-[#080F1D] text-[#D9E0E8] hover:border-[#AAB7C8] whitespace-nowrap"
            >
              Upload Image
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept="image/png,image/jpeg,image/webp"
              onChange={handleUploadFile}
              className="hidden"
            />
          </>
        ) : (
          <>
            <button
              type="button"
              onClick={captureCameraFrame}
              className="px-3 py-1.5 text-xs font-medium bg-amber-500 text-slate-950 hover:bg-amber-400 whitespace-nowrap"
            >
              Capture Frame
            </button>
            <button
              type="button"
              onClick={stopCamera}
              className="px-3 py-1.5 text-xs border border-[#2E3A4D] bg-[#080F1D] text-[#D9E0E8] hover:border-[#AAB7C8] whitespace-nowrap"
            >
              Cancel
            </button>
          </>
        )}
      </div>
    </div>
  );
}
