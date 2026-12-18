import { useEffect, useState } from 'react';
import { AppLayout } from '@/layouts/AppLayout';
import { AnalysisPage } from '@/pages/AnalysisPage';
import { BiomarkersPage } from '@/pages/BiomarkersPage';
import { DashboardPage } from '@/pages/DashboardPage';
import { EvaluationPage } from '@/pages/EvaluationPage';
import { ExplainabilityPage } from '@/pages/ExplainabilityPage';
import { GradingResultsPage } from '@/pages/GradingResultsPage';
import { HistoryPage } from '@/pages/HistoryPage';
import { LandingPage } from '@/pages/LandingPage';
import { PreprocessingPage } from '@/pages/PreprocessingPage';
import { ReportPage } from '@/pages/ReportPage';
import { SettingsModelsPage } from '@/pages/SettingsModelsPage';
import { UploadPage } from '@/pages/UploadPage';
import { fetchHealth } from '@/services/api';
import type { HealthResponse, PageId } from '@/types/api';

const STORAGE_KEY = 'histopathology_active_analysis_id';

export default function App() {
  const [darkMode, setDarkMode] = useState(false);
  const [activePage, setActivePage] = useState<PageId>('landing');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [analysisId, setAnalysisId] = useState<string | null>(() => {
    try {
      return localStorage.getItem(STORAGE_KEY);
    } catch {
      return null;
    }
  });

  useEffect(() => {
    document.documentElement.classList.toggle('dark', darkMode);
  }, [darkMode]);

  useEffect(() => {
    fetchHealth()
      .then(setHealth)
      .catch(() => setHealth(null));
  }, []);

  const selectAnalysis = (id: string) => {
    setAnalysisId(id);
    try {
      localStorage.setItem(STORAGE_KEY, id);
    } catch {
      // ignore storage errors
    }
  };

  const renderPage = () => {
    switch (activePage) {
      case 'landing':
        return <LandingPage onNavigate={setActivePage} />;
      case 'dashboard':
        return <DashboardPage onNavigate={setActivePage} onSelectAnalysis={selectAnalysis} />;
      case 'upload':
        return <UploadPage onUploaded={selectAnalysis} onNavigate={setActivePage} />;
      case 'preprocess':
        return <PreprocessingPage analysisId={analysisId} onNavigate={setActivePage} />;
      case 'analyze':
        return <AnalysisPage analysisId={analysisId} onNavigate={setActivePage} />;
      case 'grading':
        return <GradingResultsPage analysisId={analysisId} onNavigate={setActivePage} />;
      case 'biomarkers':
        return <BiomarkersPage analysisId={analysisId} onNavigate={setActivePage} />;
      case 'explainability':
        return <ExplainabilityPage analysisId={analysisId} onNavigate={setActivePage} />;
      case 'evaluation':
        return <EvaluationPage />;
      case 'history':
        return <HistoryPage onSelectAnalysis={selectAnalysis} onNavigate={setActivePage} />;
      case 'report':
        return <ReportPage analysisId={analysisId} onNavigate={setActivePage} />;
      case 'settings':
        return <SettingsModelsPage />;
      default:
        return <LandingPage onNavigate={setActivePage} />;
    }
  };

  return (
    <AppLayout
      activePage={activePage}
      onNavigate={setActivePage}
      darkMode={darkMode}
      onToggleDark={() => setDarkMode((prev) => !prev)}
      health={health}
      activeAnalysisId={analysisId}
    >
      {renderPage()}
    </AppLayout>
  );
}
