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
      fgRef.current.d3Force('charge').strength(-300);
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
        opacity: 0.35,
      }}
    >
      <ForceGraph2D
        ref={fgRef}
        graphData={data}
        width={dims.w}
        height={dims.h}
        backgroundColor="transparent"
        d3AlphaTarget={0.01}
        d3AlphaDecay={0.01}
        d3VelocityDecay={0.3}
        nodeCanvasObject={(node, ctx) => {
          if (!isFinite(node.x) || !isFinite(node.y)) return;
          
          const gradient = ctx.createRadialGradient(node.x, node.y, 0, node.x, node.y, 12);
          gradient.addColorStop(0, `${node.color}22`);
          gradient.addColorStop(1, 'transparent');
          ctx.fillStyle = gradient;
          ctx.beginPath();
          ctx.arc(node.x, node.y, 12, 0, 2 * Math.PI, false);
          ctx.fill();

          ctx.beginPath();
          ctx.arc(node.x, node.y, 3.5, 0, 2 * Math.PI, false);
          ctx.fillStyle = node.color;
          ctx.fill();
          
          ctx.beginPath();
          ctx.arc(node.x - 1, node.y - 1, 0.8, 0, 2 * Math.PI, false);
          ctx.fillStyle = 'rgba(255,255,255,0.4)';
          ctx.fill();
        }}
        nodeCanvasObjectMode={() => 'replace'}
        linkColor={() => 'rgba(129, 140, 248, 0.15)'}
        linkWidth={1}
        enableZoomInteraction={false}
        enablePanInteraction={false}
        enableNodeDrag={false}
        cooldownTime={Infinity}
      />
    </div>
  );
}
