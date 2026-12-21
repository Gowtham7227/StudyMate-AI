export type DashboardLang = 'en' | 'te';

export function resolveDashboardLanguage(preferredLanguage?: string | null): DashboardLang {
  if (preferredLanguage && preferredLanguage.toLowerCase().startsWith('te')) {
    return 'te';
  }
  return 'en';
}

export interface DashboardCopy {
  loadingTitle: string;
  loadingSub: string;
  errorTitle: string;
  authErrorHint: string;
  tryAgain: string;
  backToTutor: string;
  dashboardTitle: string;
  refresh: string;
  langToggleEn: string;
  langToggleTe: string;
  studentLabel: string;
  classLabel: string;
  emptyHistoryTitle: string;
  emptyHistoryBody: string;
  startFirstPractice: string;
  // KPI / Section A
  overallProgressLabel: string;
  topicsMasteredLabel: string;
  topicsMasteredSub: string;
  needsRevisionLabel: string;
  needsRevisionSubYes: string;
  needsRevisionSubNo: string;
  questionsAnsweredLabel: string;
  accuracyLabel: string;
  accuracyInsufficient: string;
  confidenceLabel: string;
  confidenceSub: string;
  insufficientEvidenceBadge: string;
  insufficientEvidenceNote: string;
  // Tabs
  tabOverview: string;
  tabSyllabus: string;
  tabMisconceptions: string;
  tabRevision: string;
  // Section D: Adaptive recommendation
  adaptiveTitle: string;
  recommendedTopicLabel: string;
  recommendedDifficultyLabel: string;
  selectionReasonLabel: string;
  evidenceConfidenceLabel: string;
  difficultyDisclaimer: string;
  startRecommendedQuiz: string;
  // Section C: Weak & revision
  focusTitle: string;
  focusBody: string;
  practiceNow: string;
  repeatedMisconceptionLabel: string;
  revisionDueBadge: string;
  suggestedActionLabel: string;
  // Section B: Topic Mastery & Chart
  subjectChartTitle: string;
  subjectChartAria: string;
  topicMasterySnapshotTitle: string;
  allSubjects: string;
  calibratedMasteryLabel: string;
  trendLabel: string;
  lastPracticedLabel: string;
  notPracticedYet: string;
  unavailableLabel: string;
  // Misconceptions & Revision tabs
  activeMisconceptionsTitle: string;
  activeMisconceptionsDesc: string;
  noActiveMisconceptions: string;
  targetPractice: string;
  resolvedMisconceptionsTitle: string;
  resolvedMisconceptionsDesc: string;
  noResolvedMisconceptions: string;
  spacedRepetitionTitle: string;
  spacedRepetitionDesc: string;
  dueForReviewTitle: string;
  allCaughtUp: string;
  reviewNow: string;
  upcomingReviewsTitle: string;
  noUpcomingReviews: string;
  recentActivityTitle: string;
}

const EN_COPY: DashboardCopy = {
  loadingTitle: 'Loading Learning Progress...',
  loadingSub: 'Analyzing topic mastery, confidence, and adaptive recommendations',
  errorTitle: 'Unable to load progress',
  authErrorHint: 'Please sign in or register your student profile to view your verified learning dashboard.',
  tryAgain: 'Try Again',
  backToTutor: '← Back to Tutor',
  dashboardTitle: '📊 Learning Progress & Mastery',
  refresh: '🔄 Refresh',
  langToggleEn: 'English',
  langToggleTe: 'తెలుగు',
  studentLabel: 'Student:',
  classLabel: 'Class',
  emptyHistoryTitle: 'Start Your Learning Journey',
  emptyHistoryBody:
    'You have not completed any evaluated quizzes yet. Evidence is currently insufficient to estimate mastery—try a quick foundational quiz to build your profile.',
  startFirstPractice: '🚀 Start Diagnostic Quiz',
  overallProgressLabel: 'OVERALL MASTERY',
  topicsMasteredLabel: 'TOPICS MASTERED',
  topicsMasteredSub: 'Mastery ≥ 80% with sufficient evidence',
  needsRevisionLabel: 'NEEDS REVISION',
  needsRevisionSubYes: 'Requires concept review',
  needsRevisionSubNo: 'All practiced topics on track',
  questionsAnsweredLabel: 'PRACTICE TURNS',
  accuracyLabel: 'VERIFIED ACCURACY',
  accuracyInsufficient: 'Needs ≥ 3 evaluated answers',
  confidenceLabel: 'EVIDENCE CONFIDENCE',
  confidenceSub: 'Shown separately from score',
  insufficientEvidenceBadge: 'Insufficient Evidence',
  insufficientEvidenceNote: 'Answer at least 3 questions for a reliable mastery score.',
  tabOverview: '📌 Overview & Priorities',
  tabSyllabus: '📚 Full Curriculum Topics',
  tabMisconceptions: '🧠 Misconceptions',
  tabRevision: '📅 Spaced Repetition',
  adaptiveTitle: '🎯 Recommended Next Quiz',
  recommendedTopicLabel: 'Recommended Topic',
  recommendedDifficultyLabel: 'Recommended Difficulty',
  selectionReasonLabel: 'Why this fits now',
  evidenceConfidenceLabel: 'Evidence Confidence',
  difficultyDisclaimer:
    'Recommended difficulty guides your study pacing and does not guarantee independent verification of generated question complexity.',
  startRecommendedQuiz: 'Start Recommended Quiz →',
  focusTitle: 'Recommended Focus & Revision Topics',
  focusBody:
    'Topics with lower mastery, declining trends, repeated mistakes, or scheduled revision appear here with suggested next steps.',
  practiceNow: '🎯 Practice Now',
  repeatedMisconceptionLabel: 'Repeated pattern noticed',
  revisionDueBadge: 'Revision Due',
  suggestedActionLabel: 'Suggested next step:',
  subjectChartTitle: 'Subject-Wise Mastery & Confidence Overview',
  subjectChartAria: 'Subject-wise mastery percentage comparison chart',
  topicMasterySnapshotTitle: 'Topic Mastery & Trends',
  allSubjects: 'All Subjects',
  calibratedMasteryLabel: 'Calibrated Mastery',
  trendLabel: 'Trend',
  lastPracticedLabel: 'Last practiced',
  notPracticedYet: 'Not practiced yet',
  unavailableLabel: 'Insufficient data',
  activeMisconceptionsTitle: 'Active Concept Misconceptions',
  activeMisconceptionsDesc:
    'Concept gaps identified during recent quiz evaluations. Your tutor addresses these automatically in explanations and quizzes.',
  noActiveMisconceptions: '🎉 No active misconceptions! Your recent answers demonstrate strong understanding.',
  targetPractice: '🎯 Target Practice',
  resolvedMisconceptionsTitle: 'Resolved Misconceptions',
  resolvedMisconceptionsDesc: 'Concepts where you previously struggled and later demonstrated correct understanding.',
  noResolvedMisconceptions: 'No resolved misconceptions recorded yet. Keep practicing!',
  spacedRepetitionTitle: '🧠 Spaced Repetition Memory Ladder (1 → 3 → 7 → 14 → 30 Days)',
  spacedRepetitionDesc:
    'StudyMate schedules review intervals for long-term memory. Strong recall extends the interval; mistakes reset reinforcement to 1 day.',
  dueForReviewTitle: 'Due for Review Now',
  allCaughtUp: '✨ All caught up! No topics currently overdue for review.',
  reviewNow: '⚡ Review Now',
  upcomingReviewsTitle: '📅 Upcoming Scheduled Reviews',
  noUpcomingReviews: 'No future reviews scheduled yet. Complete quizzes to schedule retention reviews!',
  recentActivityTitle: '🕒 Recent Learning Activity',
};

const TE_COPY: DashboardCopy = {
  loadingTitle: 'మీ అభ్యాస ప్రగతిని లోడ్ చేస్తోంది...',
  loadingSub: 'అంశాల నైపుణ్యం, ఆధార విశ్వాసం మరియు అభ్యాస సూచనలను పరిశీలిస్తోంది',
  errorTitle: 'ప్రగతి వివరాలను లోడ్ చేయలేకపోయాము',
  authErrorHint: 'మీ వ్యక్తిగత ప్రగతి డాష్‌బోర్డ్ చూడటానికి దయచేసి సైన్ ఇన్ లేదా నమోదు చేయండి.',
  tryAgain: 'మళ్లీ ప్రయత్నించండి',
  backToTutor: '← ట్యూటర్‌కు తిరిగి వెళ్ళండి',
  dashboardTitle: '📊 అభ్యాస ప్రగతి & నైపుణ్యం',
  refresh: '🔄 రిఫ్రెష్',
  langToggleEn: 'English',
  langToggleTe: 'తెలుగు',
  studentLabel: 'విద్యార్థి:',
  classLabel: 'తరగతి',
  emptyHistoryTitle: 'మీ అభ్యాస ప్రయాణాన్ని ప్రారంభించండి',
  emptyHistoryBody:
    'మీరు ఇంకా మూల్యాంకనం చేసిన క్విజ్ ప్రశ్నలు పూర్తి చేయలేదు. నైపుణ్యాన్ని అంచనా వేయడానికి ప్రాథమిక క్విజ్‌తో ప్రారంభించండి.',
  startFirstPractice: '🚀 ప్రారంభ క్విజ్ మొదలుపెట్టండి',
  overallProgressLabel: 'మొత్తం నైపుణ్యం',
  topicsMasteredLabel: 'నైపుణ్యం సాధించినవి',
  topicsMasteredSub: 'తగిన ఆధారాలతో ≥ 80% నైపుణ్యం',
  needsRevisionLabel: 'పునశ్చరణ అవసరం',
  needsRevisionSubYes: 'భావనల పునశ్చరణ అవసరం',
  needsRevisionSubNo: 'అన్ని అంశాలు సవ్యంగా ఉన్నాయి',
  questionsAnsweredLabel: 'అభ్యాస ప్రశ్నలు',
  accuracyLabel: 'ఖచ్చితత్వం',
  accuracyInsufficient: 'కనీసం 3 ప్రశ్నలు అవసరం',
  confidenceLabel: 'ఆధార విశ్వాసం',
  confidenceSub: 'స్కోర్ నుండి వేరుగా చూపబడింది',
  insufficientEvidenceBadge: 'తగినంత ఆధారం లేదు',
  insufficientEvidenceNote: 'విశ్వసనీయ నైపుణ్య స్కోర్ కోసం కనీసం 3 ప్రశ్నలకు సమాధానం ఇవ్వండి.',
  tabOverview: '📌 సమగ్ర అవలోకనం',
  tabSyllabus: '📚 పూర్తి సిలబస్ అంశాలు',
  tabMisconceptions: '🧠 భావన లోపాలు',
  tabRevision: '📅 పునశ్చరణ షెడ్యూల్',
  adaptiveTitle: '🎯 సిఫార్సు చేయబడిన తదుపరి క్విజ్',
  recommendedTopicLabel: 'సిఫార్సు చేసిన అంశం',
  recommendedDifficultyLabel: 'సిఫార్సు చేసిన క్లిష్టత',
  selectionReasonLabel: 'ఈ సూచన కారణం',
  evidenceConfidenceLabel: 'ఆధార విశ్వాసం',
  difficultyDisclaimer:
    'సూచించిన క్లిష్టత మీ అభ్యాస వేగం కోసమే; ఉత్పత్తి అయ్యే ప్రతి ప్రశ్న కఠినత్వానికి స్వతంత్ర ధృవీకరణ కాదు.',
  startRecommendedQuiz: 'సిఫార్సు క్విజ్ ప్రారంభించండి →',
  focusTitle: 'దృష్టి పెట్టవలసిన & పునశ్చరణ అంశాలు',
  focusBody: 'తక్కువ నైపుణ్యం, తగ్గుతున్న స్కోర్ లేదా పునశ్చరణ అవసరమైన అంశాలు ఇక్కడ చూపబడతాయి.',
  practiceNow: '🎯 ఇప్పుడే అభ్యాసం చేయండి',
  repeatedMisconceptionLabel: 'తరచుగా వచ్చే తప్పు గుర్తించబడింది',
  revisionDueBadge: 'పునశ్చరణ సమయం',
  suggestedActionLabel: 'సూచించిన తదుపరి చర్య:',
  subjectChartTitle: 'సబ్జెక్టుల వారీ నైపుణ్యం & విశ్వాసం',
  subjectChartAria: 'సబ్జెక్టుల వారీ నైపుణ్యం చార్ట్',
  topicMasterySnapshotTitle: 'అంశాల నైపుణ్యం & ధోరణి',
  allSubjects: 'అన్ని సబ్జెక్టులు',
  calibratedMasteryLabel: 'లెక్కించిన నైపుణ్యం',
  trendLabel: 'ధోరణి',
  lastPracticedLabel: 'చివరి అభ్యాసం',
  notPracticedYet: 'ఇంకా అభ్యాసం చేయలేదు',
  unavailableLabel: 'తగినంత డేటా లేదు',
  activeMisconceptionsTitle: 'ప్రస్తుత భావన లోపాలు',
  activeMisconceptionsDesc: 'ఇటీవలి క్విజ్‌లలో గుర్తించిన లోపాలు. వీటిని ట్యూటర్ తదుపరి పాఠాల్లో సరిదిద్దుతుంది.',
  noActiveMisconceptions: '🎉 క్రియాశీల లోపాలు ఏవీ లేవు!',
  targetPractice: '🎯 లక్ష్య అభ్యాసం',
  resolvedMisconceptionsTitle: 'సరిదిద్దబడిన భావనలు',
  resolvedMisconceptionsDesc: 'మునుపు కష్టపడి, ఇప్పుడు సరిగ్గా అర్థం చేసుకున్న అంశాలు.',
  noResolvedMisconceptions: 'ఇంకా సరిదిద్దిన అంశాలు లేవు.',
  spacedRepetitionTitle: '🧠 స్పేస్‌డ్ రిపిటీషన్ మెమరీ నిచ్చెన (1 → 3 → 7 → 14 → 30 రోజులు)',
  spacedRepetitionDesc: 'దీర్ఘకాలిక గుర్తుండేందుకు పునశ్చరణ వ్యవధులను ప్లాన్ చేస్తుంది.',
  dueForReviewTitle: 'ఇప్పుడు పునశ్చరణ చేయవలసినవి',
  allCaughtUp: '✨ అన్నీ సమయానికి పూర్తయ్యాయి! పెండింగ్ పునశ్చరణలు లేవు.',
  reviewNow: '⚡ ఇప్పుడే రివ్యూ చేయండి',
  upcomingReviewsTitle: '📅 రాబోయే పునశ్చరణలు',
  noUpcomingReviews: 'భవిష్యత్ పునశ్చరణలు ఇంకా షెడ్యూల్ కాలేదు.',
  recentActivityTitle: '🕒 ఇటీవలి అభ్యాస కార్యకలాపాలు',
};

export function getDashboardCopy(lang: DashboardLang): DashboardCopy {
  return lang === 'te' ? TE_COPY : EN_COPY;
}

export function formatEvidenceLevel(level: string | undefined, lang: DashboardLang): string {
  const norm = (level || 'none').toLowerCase();
  if (lang === 'te') {
    if (norm === 'high') return 'అధిక ఆధారం';
    if (norm === 'moderate') return 'మధ్యస్థ ఆధారం';
    if (norm === 'low' || norm === 'insufficient') return 'తగినంత ఆధారం లేదు';
    return 'ఆధారం లేదు';
  }
  if (norm === 'high') return 'High Confidence';
  if (norm === 'moderate') return 'Moderate Confidence';
  if (norm === 'low' || norm === 'insufficient') return 'Insufficient Evidence';
  return 'No Evidence';
}

export function formatTrendLabel(trend: string | undefined, lang: DashboardLang): string {
  const norm = (trend || 'insufficient_data').toLowerCase();
  if (lang === 'te') {
    if (norm === 'improving') return '↗ మెరుగుపడుతోంది';
    if (norm === 'declining') return '↘ తగ్గుతోంది';
    if (norm === 'stable') return '→ స్థిరంగా ఉంది';
    return '• ప్రారంభ దశ';
  }
  if (norm === 'improving') return '↗ Improving';
  if (norm === 'declining') return '↘ Declining';
  if (norm === 'stable') return '→ Stable';
  return '• Gathering baseline';
}

export function formatDifficultyLabel(diff: string | undefined, lang: DashboardLang): string {
  const norm = (diff || 'easy').toLowerCase();
  if (lang === 'te') {
    if (norm === 'challenging') return 'సవాలైనది (Challenging)';
    if (norm === 'medium') return 'మధ్యస్థం (Medium)';
    return 'సులభం (Easy)';
  }
  if (norm === 'challenging') return 'Challenging';
  if (norm === 'medium') return 'Medium';
  return 'Easy';
}

export function formatMasteryStatusLabel(
  knowledgeStatus: string | undefined,
  legacyStatus: string | undefined,
  evaluatedQuestions: number | undefined,
  lang: DashboardLang
): { key: 'strong' | 'developing' | 'weak' | 'insufficient_evidence' | 'not_started'; label: string } {
  // Never label a topic Strong / Mastered when evaluated sample count is explicitly < 3.
  const hasExplicitInsufficient =
    evaluatedQuestions !== undefined && evaluatedQuestions > 0 && evaluatedQuestions < 3;

  if (knowledgeStatus === 'insufficient_evidence' || hasExplicitInsufficient) {
    return {
      key: 'insufficient_evidence',
      label: lang === 'te' ? 'తగినంత ఆధారం లేదు' : 'Insufficient Evidence',
    };
  }
  if (knowledgeStatus === 'strong') {
    return {
      key: 'strong',
      label: lang === 'te' ? 'బలంగా ఉంది 🏆' : 'Strong 🏆',
    };
  }
  if (knowledgeStatus === 'developing') {
    return {
      key: 'developing',
      label: lang === 'te' ? 'అభివృద్ధి చెందుతోంది ⏳' : 'Developing ⏳',
    };
  }
  if (knowledgeStatus === 'weak') {
    return {
      key: 'weak',
      label: lang === 'te' ? 'అభ్యాసం అవసరం ⚠️' : 'Weak ⚠️',
    };
  }
  if (knowledgeStatus === 'not_started') {
    return {
      key: 'not_started',
      label: lang === 'te' ? 'ప్రారంభించలేదు' : 'Not Started',
    };
  }

  // Legacy fallback only when Phase C1 knowledge_status is absent in older test mocks
  if (legacyStatus === 'mastered' && evaluatedQuestions === undefined) {
    return {
      key: 'strong',
      label: lang === 'te' ? 'నైపుణ్యం 🏆' : 'Mastered 🏆',
    };
  }
  if (legacyStatus === 'in_progress') {
    return {
      key: 'developing',
      label: lang === 'te' ? 'అభ్యాసంలో ఉంది ⏳' : 'In Progress ⏳',
    };
  }
  return {
    key: 'not_started',
    label: lang === 'te' ? 'ప్రారంభించలేదు' : 'Not Started',
  };
}

export function getSuggestedActionText(
  params: {
    statusKey: string;
    trend?: string;
    needsRevision?: boolean;
    repeatedMisconceptions?: number;
  },
  lang: DashboardLang
): string {
  const { statusKey, trend, needsRevision, repeatedMisconceptions } = params;
  if (lang === 'te') {
    if ((repeatedMisconceptions || 0) > 0) return 'భావన లోపాన్ని సరిదిద్దే సులభ ప్రశ్నలతో అభ్యాసం చేయండి.';
    if (trend === 'declining') return 'ఇటీవలి తప్పులను పునఃపరిశీలించి రివిజన్ క్విజ్ చేయండి.';
    if (needsRevision || statusKey === 'weak') return 'సూత్రాలను సమీక్షించి ప్రాథమిక ప్రశ్నలు సాధన చేయండి.';
    if (statusKey === 'insufficient_evidence') return 'మరికొన్ని ప్రశ్నలకు సమాధానం ఇచ్చి ప్రొఫైల్ బలపరుచుకోండి.';
    if (statusKey === 'strong') return 'కఠినమైన అనువర్తన ప్రశ్నలతో నైపుణ్యాన్ని పరీక్షించుకోండి.';
    return 'మధ్యస్థ స్థాయి అభ్యాసంతో కొనసాగండి.';
  }
  if ((repeatedMisconceptions || 0) > 0) {
    return 'Practice foundational problems targeting your recurring mistake pattern.';
  }
  if (trend === 'declining') {
    return 'Review core steps now to reverse the recent score drop.';
  }
  if (needsRevision || statusKey === 'weak') {
    return 'Revisit verified formulas and solve guided foundational questions.';
  }
  if (statusKey === 'insufficient_evidence') {
    return 'Complete more quiz turns to build reliable mastery evidence.';
  }
  if (statusKey === 'strong') {
    return 'Try challenging application questions to stay sharp.';
  }
  return 'Continue with moderate practice to build consistency.';
}
