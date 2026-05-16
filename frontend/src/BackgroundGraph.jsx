import { useRef, useEffect, useMemo, useState } from 'react';
import ForceGraph2D from 'react-force-graph-2d';

const NODE_COUNT = 100;
const LINK_COUNT = 140;

function generateData() {
  const nodes = Array.from({ length: NODE_COUNT }, (_, i) => ({ 
    id: i, 
    val: Math.random() * 5 + 3,
    color: Math.random() > 0.8 ? '#c084fc' : '#818cf8'
  }));
  const links = [];
  const seen = new Set();
  while (links.length < LINK_COUNT) {
    const s = Math.floor(Math.random() * NODE_COUNT);
    const t = Math.floor(Math.random() * NODE_COUNT);
    const key = s < t ? `${s}-${t}` : `${t}-${s}`;
    if (s !== t && !seen.has(key)) {
      seen.add(key);
      links.push({ source: s, target: t });
    }
  }
  return { nodes, links };
}

export default function BackgroundGraph() {
  const fgRef = useRef();
  const [dims, setDims] = useState({ w: window.innerWidth, h: window.innerHeight });
  const data = useMemo(() => generateData(), []);

  useEffect(() => {
    const handler = () => setDims({ w: window.innerWidth, h: window.innerHeight });
    window.addEventListener('resize', handler);
    
    if (fgRef.current) {
      // Gentle repulsion to maintain structure
      fgRef.current.d3Force('charge').strength(-400);
      // Keep it centered but loose
      fgRef.current.d3Force('center').strength(0.05);
    }

    return () => window.removeEventListener('resize', handler);
  }, []);

  return (
    <div
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: -1,
        pointerEvents: 'none',
        opacity: 0.5,
      }}
    >
      <ForceGraph2D
        ref={fgRef}
        graphData={data}
        width={dims.w}
        height={dims.h}
        backgroundColor="transparent"
        d3AlphaTarget={0.05} // Keeps the simulation from settling (drifting)
        d3AlphaDecay={0.001} // Very slow cooldown
        d3VelocityDecay={0.15} // Low friction for smooth flow
        nodeCanvasObject={(node, ctx) => {
          if (!isFinite(node.x) || !isFinite(node.y)) return;
          
          // Subtle hover offset using sine wave for more "biological" motion
          const time = Date.now() / 2000;
          const offsetX = Math.sin(time + node.id) * 2;
          const offsetY = Math.cos(time + node.id * 0.7) * 2;
          const nx = node.x + offsetX;
          const ny = node.y + offsetY;

          const gradient = ctx.createRadialGradient(nx, ny, 0, nx, ny, 14);
          gradient.addColorStop(0, `${node.color}44`);
          gradient.addColorStop(1, 'transparent');
          ctx.fillStyle = gradient;
          ctx.beginPath();
          ctx.arc(nx, ny, 14, 0, 2 * Math.PI, false);
          ctx.fill();

          ctx.beginPath();
          ctx.arc(nx, ny, 4, 0, 2 * Math.PI, false);
          ctx.fillStyle = node.color;
          ctx.fill();
          
          ctx.beginPath();
          ctx.arc(nx - 1, ny - 1, 1, 0, 2 * Math.PI, false);
          ctx.fillStyle = 'rgba(255,255,255,0.6)';
          ctx.fill();
        }}
        nodeCanvasObjectMode={() => 'replace'}
        linkColor={() => 'rgba(139, 92, 246, 0.45)'}
        linkWidth={1.2}
        enableZoomInteraction={false}
        enablePanInteraction={false}
        enableNodeDrag={false}
        cooldownTime={Infinity}
      />
    </div>
  );
}
