import { useRef } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import { ContactShadows, Float, RoundedBox } from '@react-three/drei'

function Sheet({ position, rotation, color, accent, lines }) {
  return (
    <group position={position} rotation={rotation}>
      <RoundedBox args={[1.62, 2.12, 0.05]} radius={0.08} smoothness={5} castShadow receiveShadow>
        <meshStandardMaterial color={color} roughness={0.38} metalness={0.06} />
      </RoundedBox>
      {accent && (
        <mesh position={[0, 0.78, 0.032]}>
          <boxGeometry args={[1.28, 0.1, 0.012]} />
          <meshStandardMaterial color={accent} roughness={0.4} />
        </mesh>
      )}
      {lines.map((line, index) => (
        <mesh key={index} position={line.position}>
          <boxGeometry args={line.size} />
          <meshStandardMaterial color={line.color} roughness={0.5} />
        </mesh>
      ))}
    </group>
  )
}

const PAGE_LINES = [
  { position: [-0.08, 0.48, 0.034], size: [1.16, 0.045, 0.01], color: '#7c5cff' },
  { position: [-0.04, 0.28, 0.034], size: [1.24, 0.03, 0.008], color: '#ff8a6a' },
  { position: [-0.1, 0.14, 0.034], size: [1.12, 0.03, 0.008], color: '#f5b942' },
  { position: [-0.02, 0.0, 0.034], size: [1.28, 0.03, 0.008], color: '#5ec8b8' },
  { position: [-0.16, -0.14, 0.034], size: [1.0, 0.03, 0.008], color: '#ff8a6a' },
  { position: [-0.08, -0.28, 0.034], size: [1.16, 0.03, 0.008], color: '#c4b5fd' },
  { position: [-0.22, -0.5, 0.034], size: [0.72, 0.07, 0.01], color: '#ff6b4a' },
]

function DocumentStack() {
  const group = useRef(null)

  useFrame((state) => {
    if (!group.current) return
    const time = state.clock.elapsedTime
    group.current.rotation.y = Math.sin(time * 0.55) * 0.16 + state.pointer.x * 0.18
    group.current.rotation.x = Math.sin(time * 0.4) * 0.05 + state.pointer.y * 0.08
  })

  return (
    <group ref={group} scale={0.62}>
      <Float speed={1.4} rotationIntensity={0.04} floatIntensity={0.28}>
        <Sheet position={[-0.34, 0.08, -0.22]} rotation={[0, -0.16, 0.05]} color="#7c5cff" accent="#ffe08a" lines={[]} />
        <Sheet position={[0.3, -0.02, -0.06]} rotation={[0, 0.14, -0.04]} color="#ffe08a" accent="#ff6b4a" lines={[]} />
        <Sheet position={[0, 0.02, 0.14]} rotation={[0, -0.04, 0.015]} color="#ffffff" accent="#7c5cff" lines={PAGE_LINES} />
      </Float>
      <ContactShadows position={[0, -1.45, 0]} opacity={0.32} scale={5} blur={2.2} far={1.6} color="#5b3fd4" />
    </group>
  )
}

const FLYING = [
  { from: [-1.35, 0.85, 0.2], rot: [0.2, -0.45, 0.25], color: '#fff8f2', lines: PAGE_LINES },
  { from: [1.35, 0.6, 0], rot: [-0.12, 0.5, -0.18], color: '#ffe08a', lines: [] },
  { from: [-1.15, -0.8, 0.15], rot: [0.22, 0.2, 0.28], color: '#7c5cff', lines: [] },
  { from: [1.2, -0.75, 0.18], rot: [-0.16, -0.35, 0.12], color: '#ff8a6a', lines: [] },
  { from: [0.05, 1.15, -0.05], rot: [0.08, 0.12, -0.22], color: '#5ec8b8', lines: [] },
  { from: [-0.15, -1.15, 0.22], rot: [0.12, -0.12, 0.16], color: '#c4b5fd', lines: [] },
]

function easeInOut(value) {
  return value < 0.5 ? 2 * value * value : 1 - ((-2 * value + 2) ** 2) / 2
}

function FlyingPages() {
  const sheets = useRef([])

  useFrame((state) => {
    const cycle = (state.clock.elapsedTime % 2.6) / 2.6
    let gather = 0
    if (cycle < 0.64) gather = easeInOut(cycle / 0.64)
    else if (cycle < 0.8) gather = 1
    else gather = 1 - easeInOut((cycle - 0.8) / 0.2)

    sheets.current.forEach((sheet, index) => {
      if (!sheet) return
      const start = FLYING[index].from
      const end = [index * 0.012, index * 0.01, index * 0.028]
      const rot = FLYING[index].rot
      sheet.position.set(
        start[0] + (end[0] - start[0]) * gather,
        start[1] + (end[1] - start[1]) * gather,
        start[2] + (end[2] - start[2]) * gather,
      )
      sheet.rotation.set(
        rot[0] * (1 - gather),
        rot[1] * (1 - gather),
        rot[2] * (1 - gather),
      )
    })
  })

  return (
    <group scale={0.5}>
      {FLYING.map((sheet, index) => (
        <group
          key={sheet.color}
          ref={(node) => {
            sheets.current[index] = node
          }}
          position={sheet.from}
          rotation={sheet.rot}
        >
          <Sheet position={[0, 0, 0]} rotation={[0, 0, 0]} color={sheet.color} lines={sheet.lines} />
        </group>
      ))}
    </group>
  )
}

export default function DocumentScene({ merging = false }) {
  return (
    <div className={`scene-wrap ${merging ? 'is-merging' : ''}`}>
      <Canvas
        camera={{ position: [0, 0.02, 6.6], fov: 30 }}
        dpr={[1, 1.5]}
        gl={{ antialias: true, alpha: true }}
      >
        <ambientLight intensity={1.15} />
        <directionalLight position={[2.2, 3.2, 4]} intensity={1.35} />
        <directionalLight position={[-2.4, 0.4, 3]} intensity={0.45} color="#ffd0c2" />
        <pointLight position={[0, 0.4, 2.4]} intensity={0.35} color="#ffffff" />
        {merging ? <FlyingPages /> : <DocumentStack />}
      </Canvas>
      {merging && <p className="merge-label">Gathering pages into one</p>}
    </div>
  )
}
