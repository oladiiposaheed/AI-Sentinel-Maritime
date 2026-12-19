'use client';

import React from 'react';

export function SentinelBrandLogo({ className = 'h-8 w-8' }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 44 44"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-label="Sentinel Maritime Logo"
    >
      <defs>
        <linearGradient id="smPrimary" x1="4" y1="4" x2="40" y2="40" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#00F5D4" />
          <stop offset="55%" stopColor="#10B981" />
          <stop offset="100%" stopColor="#38BDF8" />
        </linearGradient>
        <linearGradient id="smGold" x1="12" y1="8" x2="32" y2="24" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#FDE047" />
          <stop offset="100%" stopColor="#F59E0B" />
        </linearGradient>
      </defs>
      <rect
        x="3"
        y="3"
        width="38"
        height="38"
        rx="11"
        fill="#071826"
        stroke="url(#smPrimary)"
        strokeWidth="2"
      />
      <path
        d="M22 9L31 13.2V21.8C31 28.1 27.1 32.8 22 35C16.9 32.8 13 28.1 13 21.8V13.2L22 9Z"
        fill="#0A2336"
        stroke="url(#smGold)"
        strokeWidth="1.6"
      />
      <path
        d="M22 13.5V27.5M17.5 18L22 13.5L26.5 18"
        stroke="url(#smPrimary)"
        strokeWidth="2.1"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M15 29.5C17.5 27.8 19.8 31.2 22 29.5C24.2 27.8 26.5 31.2 29 29.5"
        stroke="#38BDF8"
        strokeWidth="1.8"
        strokeLinecap="round"
      />
    </svg>
  );
}

export function NimasaEmblem({ className = 'h-6 w-6' }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 36 36"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-label="NIMASA Emblem"
    >
      <circle cx="18" cy="18" r="16" fill="#082032" stroke="#38BDF8" strokeWidth="1.8" />
      <circle cx="18" cy="18" r="12.5" stroke="#FBBF24" strokeWidth="1" strokeDasharray="2.5 2" />
      <path
        d="M18 7.5V22.5M14.5 11.5H21.5M12 18.5C12 22.2 14.7 24.5 18 24.5C21.3 24.5 24 22.2 24 18.5"
        stroke="#F8FAFC"
        strokeWidth="1.8"
        strokeLinecap="round"
      />
      <path
        d="M8.5 26.5C11.5 24.5 14.5 28.5 18 26.5C21.5 24.5 24.5 28.5 27.5 26.5"
        stroke="#38BDF8"
        strokeWidth="1.8"
        strokeLinecap="round"
      />
    </svg>
  );
}

export function NigeriaEmblem({ className = 'h-5 w-7' }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 30 20"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-label="Nigeria Emblem"
    >
      <rect x="0.5" y="0.5" width="29" height="19" rx="2.5" fill="#FFFFFF" stroke="#CBD5E1" />
      <rect x="0.5" y="0.5" width="9.5" height="19" rx="2" fill="#008751" />
      <rect x="20" y="0.5" width="9.5" height="19" rx="2" fill="#008751" />
    </svg>
  );
}