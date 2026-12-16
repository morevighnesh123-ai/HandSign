import React, { useEffect, useRef } from 'react';
import type { LandmarkPayload } from '../types/handsign';

const HAND_EDGES: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [0, 9], [9, 10], [10, 11], [11, 12],
  [0, 13], [13, 14], [14, 15], [15, 16],
  [0, 17], [17, 18], [18, 19], [19, 20],
  [5, 9], [9, 13], [13, 17],
];

const TIPS = new Set([4, 8, 12, 16, 20]);

export interface RealLandmarkCanvasProps {
  landmarks: LandmarkPayload | null;
  visible: boolean;
  showLinks?: boolean;
  mirrored?: boolean;
  accentHex?: string;
  frameWidth?: number;
  frameHeight?: number;
  fitMode?: 'contain' | 'cover';
  landmarkSubRef?: React.MutableRefObject<((payload: LandmarkPayload | null) => void) | null>;
}

function drawLandmarksToCanvas(
  canvas: HTMLCanvasElement,
  landmarks: LandmarkPayload | null,
  visible: boolean,
  showLinks: boolean,
  mirrored: boolean,
  accentHex: string
): void {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const width = canvas.width;
  const height = canvas.height;
  ctx.clearRect(0, 0, width, height);

  if (!visible || !landmarks) return;

  const px = (pt: [number, number]) => {
    const x = mirrored ? (1 - pt[0]) * width : pt[0] * width;
    const y = pt[1] * height;
    return [x, y] as const;
  };

  // 1. Upper body torso & shoulders
  const body = landmarks.upper_body;
  if (body) {
    ctx.save();
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.85)';
    ctx.lineWidth = 2.2;
    const drawSeg = (a: [number, number] | null, b: [number, number] | null) => {
      if (!a || !b) return;
      const [x1, y1] = px(a);
      const [x2, y2] = px(b);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    };
    drawSeg(body.left_shoulder, body.right_shoulder);
    drawSeg(body.left_shoulder, body.left_elbow);
    drawSeg(body.right_shoulder, body.right_elbow);
    drawSeg(body.left_elbow, body.left_wrist);
    drawSeg(body.right_elbow, body.right_wrist);
    drawSeg(body.shoulder_midpoint, body.chest);

    const anchors: Array<[string, [number, number] | null, string]> = [
      ['L.SH', body.left_shoulder, '#38BDF8'],
      ['R.SH', body.right_shoulder, '#38BDF8'],
      ['MID', body.shoulder_midpoint, '#0EA5E9'],
      ['CHEST', body.chest, '#F59E0B'],
    ];
    anchors.forEach(([_label, pt, color]) => {
      if (!pt) return;
      const [x, y] = px(pt);
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(x, y, 4.5, 0, Math.PI * 2);
      ctx.fill();
    });
    ctx.restore();
  }

  // 2. Face anchors (nose, mouth corners, chin, eyes, contour)
  const face = landmarks.face;
  if (face) {
    ctx.save();
    if (face.contour.length > 2) {
      ctx.strokeStyle = 'rgba(16, 185, 129, 0.45)';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      face.contour.forEach((pt, idx) => {
        const [x, y] = px(pt);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.closePath();
      ctx.stroke();
    }
    ctx.strokeStyle = 'rgba(16, 185, 129, 0.75)';
    ctx.lineWidth = 1.5;
    const [mlx, mly] = px(face.mouth_left);
    const [mrx, mry] = px(face.mouth_right);
    ctx.beginPath();
    ctx.moveTo(mlx, mly);
    ctx.lineTo(mrx, mry);
    ctx.stroke();

    [
      { pt: face.nose, color: '#10B981', r: 3.5 },
      { pt: face.mouth, color: '#34D399', r: 3.5 },
      { pt: face.chin, color: '#FBBF24', r: 4.2 },
      { pt: face.eye_a, color: '#6EE7B7', r: 2.5 },
      { pt: face.eye_b, color: '#6EE7B7', r: 2.5 },
    ].forEach((item) => {
      const [x, y] = px(item.pt);
      ctx.fillStyle = item.color;
      ctx.beginPath();
      ctx.arc(x, y, item.r, 0, Math.PI * 2);
      ctx.fill();
    });
    ctx.restore();
  }

  // 3. Hand skeletons + optional links to body anchors
  landmarks.hands.forEach((hand) => {
    if (!hand.points || hand.points.length < 21) return;
    const isLeft = hand.handedness.toLowerCase().includes('left');
    const primaryColor = isLeft ? '#38BDF8' : accentHex;

    if (showLinks && (face || body)) {
      const wrist = px(hand.points[0]);
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = 'rgba(250, 204, 21, 0.5)';
      ctx.lineWidth = 1.25;
      if (face) {
        const chin = px(face.chin);
        ctx.beginPath();
        ctx.moveTo(wrist[0], wrist[1]);
        ctx.lineTo(chin[0], chin[1]);
        ctx.stroke();
      }
      if (body?.chest) {
        const chest = px(body.chest);
        ctx.beginPath();
        ctx.moveTo(wrist[0], wrist[1]);
        ctx.lineTo(chest[0], chest[1]);
        ctx.stroke();
      }
      ctx.restore();
    }

    ctx.save();
    ctx.strokeStyle = 'rgba(244, 244, 245, 0.8)';
    ctx.lineWidth = 2;
    HAND_EDGES.forEach(([a, b]) => {
      const [x1, y1] = px(hand.points[a]);
      const [x2, y2] = px(hand.points[b]);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    });

    hand.points.forEach((pt, idx) => {
      const [x, y] = px(pt);
      const isTip = TIPS.has(idx);
      ctx.fillStyle = isTip || idx === 0 ? primaryColor : '#FFFFFF';
      ctx.strokeStyle = '#09090B';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(x, y, isTip ? 4.3 : 2.8, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    });
    ctx.restore();
  });
}

/**
 * High-frequency canvas drawing real MediaPipe hand, face, and upper-body landmarks
 * synced over the live video aspect ratio without causing DOM node churn or root re-renders.
 */
export const RealLandmarkCanvas: React.FC<RealLandmarkCanvasProps> = ({
  landmarks,
  visible,
  showLinks = true,
  mirrored = false,
  accentHex = '#6366F1',
  frameWidth = 640,
  frameHeight = 480,
  fitMode = 'contain',
  landmarkSubRef,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const w = Math.max(160, Math.round(frameWidth || 640));
  const h = Math.max(120, Math.round(frameHeight || 480));

  useEffect(() => {
    if (canvasRef.current) {
      drawLandmarksToCanvas(canvasRef.current, landmarks, visible, showLinks, mirrored, accentHex);
    }
  }, [landmarks, visible, showLinks, mirrored, accentHex, w, h]);

  useEffect(() => {
    if (!landmarkSubRef) return;
    landmarkSubRef.current = (payload: LandmarkPayload | null) => {
      if (canvasRef.current) {
        drawLandmarksToCanvas(canvasRef.current, payload, visible, showLinks, mirrored, accentHex);
      }
    };
    return () => {
      if (landmarkSubRef.current) landmarkSubRef.current = null;
    };
  }, [landmarkSubRef, visible, showLinks, mirrored, accentHex]);

  return (
    <canvas
      ref={canvasRef}
      width={w}
      height={h}
      aria-hidden="true"
      className={`absolute inset-0 w-full h-full pointer-events-none ${
        fitMode === 'cover' ? 'object-cover' : 'object-contain'
      }`}
    />
  );
};
