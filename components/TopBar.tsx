'use client';

import React from 'react';
import { Download } from 'lucide-react';

export type LabTab = 'hub' | 'arena' | 'eeg' | 'tasks' | 'dag' | 'matrix';

interface TopBarProps {
  activeTab: LabTab;
  onSelectTab: (tab: LabTab) => void;
  onOpenExport: () => void;
}

const NAV_ITEMS: Array<{ id: LabTab; label: string }> = [
  { id: 'hub', label: 'Хаб стыковки' },
  { id: 'arena', label: 'Арена агентов' },
  { id: 'eeg', label: 'FreeEEG16' },
  { id: 'tasks', label: 'Задачи WM' },
  { id: 'dag', label: 'Среда DAG' },
];

export default function TopBar({
  activeTab,
  onSelectTab,
  onOpenExport,
}: TopBarProps) {
  return (
    <header className="w-full bg-white border-b border-slate-200">
      <div className="max-w-[1440px] mx-auto px-4 sm:px-6 h-14 flex items-center justify-between gap-4 sm:gap-8">
        {/* Zone 1: Single-line Brand Wordmark */}
        <a
          href="#top"
          onClick={(e) => {
            e.preventDefault();
            onSelectTab('hub');
          }}
          className="text-base sm:text-lg font-semibold tracking-tight text-slate-900 whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600 rounded-sm"
        >
          Neurocultivation
        </a>

        {/* Zone 2: 4 Single-line Navigation Links */}
        <nav
          aria-label="Основные разделы лаборатории"
          className="hidden md:flex items-center gap-6"
        >
          {NAV_ITEMS.map((item) => {
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onSelectTab(item.id)}
                aria-current={isActive ? 'page' : undefined}
                className={`py-4 text-sm font-medium transition-colors whitespace-nowrap shrink-0 border-b-2 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600 ${
                  isActive
                    ? 'border-blue-600 text-slate-900'
                    : 'border-transparent text-slate-600 hover:text-slate-900 hover:border-slate-300'
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </nav>

        {/* Zone 3: 1 Primary Action */}
        <div className="flex items-center shrink-0">
          <button
            type="button"
            onClick={onOpenExport}
            className="inline-flex items-center gap-2 px-4 py-2 text-xs sm:text-sm font-medium text-white bg-blue-600 hover:bg-blue-700 rounded-md transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600"
          >
            <Download className="w-4 h-4 shrink-0" aria-hidden="true" />
            <span>Экспорт данных</span>
          </button>
        </div>
      </div>

      {/* Mobile single-row scrollable nav bar (not sticky, avoids mobile sticky cap issues) */}
      <nav
        aria-label="Мобильная навигация"
        className="md:hidden border-t border-slate-100 px-4 flex items-center gap-4 overflow-x-auto"
      >
        {NAV_ITEMS.map((item) => {
          const isActive = activeTab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectTab(item.id)}
              aria-current={isActive ? 'page' : undefined}
              className={`py-2.5 text-sm font-medium whitespace-nowrap shrink-0 border-b-2 transition-colors ${
                isActive
                  ? 'border-blue-600 text-slate-900'
                  : 'border-transparent text-slate-600'
              }`}
            >
              {item.label}
            </button>
          );
        })}
      </nav>
    </header>
  );
}
