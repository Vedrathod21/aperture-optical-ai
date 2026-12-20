interface DynastyEmblemProps {
  size?: number;
  className?: string;
}

/**
 * Original geometric Cloud Dynasty emblem:
 * interlocking sovereign aperture rings, celestial meridian axis, and infinity arc.
 */
export function DynastyEmblem({ size = 48, className = "" }: DynastyEmblemProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 64 64"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-label="Cloud Dynasty emblem"
    >
      <circle cx="32" cy="32" r="28" stroke="#AAB7C8" strokeOpacity="0.28" strokeWidth="1" />
      <g className="cd-orbit-slow">
        <circle
          cx="32"
          cy="32"
          r="24"
          stroke="#C8A96B"
          strokeOpacity="0.55"
          strokeWidth="1"
          strokeDasharray="18 10 4 10"
        />
      </g>
      <path
        d="M14 38C18.5 28 24.8 23 32 23C39.2 23 45.5 28 50 38"
        stroke="#D9E0E8"
        strokeWidth="1.25"
        strokeLinecap="round"
      />
      <path
        d="M19 36C23 42.5 27.5 45.5 32 45.5C36.5 45.5 41 42.5 45 36"
        stroke="#C8A96B"
        strokeWidth="1.2"
        strokeLinecap="round"
      />
      <line x1="32" y1="11" x2="32" y2="53" stroke="#AAB7C8" strokeOpacity="0.45" strokeWidth="0.9" />
      <polygon points="32,16 35.2,23 32,30 28.8,23" fill="#F4F3EF" fillOpacity="0.92" />
      <circle cx="32" cy="32" r="2.2" fill="#C8A96B" />
    </svg>
  );
}
