import type { Metadata } from 'next';
import { IBM_Plex_Sans, IBM_Plex_Mono } from 'next/font/google';
import './globals.css';

const plexSans = IBM_Plex_Sans({
  subsets: ['latin', 'cyrillic'],
  weight: ['400', '500', '600', '700'],
  variable: '--font-sans',
  display: 'swap',
});

const plexMono = IBM_Plex_Mono({
  subsets: ['latin', 'cyrillic'],
  weight: ['400', '500', '600'],
  variable: '--font-mono',
  display: 'swap',
});

export const metadata: Metadata = {
  title: 'Neurocultivation — Working-Memory Agent',
  description:
    'Device-free working-memory state estimator, adaptive cognitive tasks, branching DAG value-evolution environment, and optional FreeEEG16 phase-relational workbench.',
  openGraph: {
    title: 'Neurocultivation — Working-Memory Agent',
    description:
      'Device-free working-memory state estimator, adaptive cognitive tasks, branching DAG value-evolution environment, and optional FreeEEG16 phase-relational workbench.',
    type: 'website',
  },
  twitter: {
    card: 'summary_large_image',
    title: 'Neurocultivation — Working-Memory Agent',
    description:
      'Device-free working-memory state estimator, adaptive cognitive tasks, branching DAG value-evolution environment, and optional FreeEEG16 phase-relational workbench.',
  },
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="ru" className={`${plexSans.variable} ${plexMono.variable}`}>
      <body
        suppressHydrationWarning
        className="font-sans bg-[#F8FAFC] text-slate-900 antialiased selection:bg-blue-100 selection:text-blue-900"
      >
        {children}
      </body>
    </html>
  );
}
