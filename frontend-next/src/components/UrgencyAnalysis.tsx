'use client';

/**
 * Urgency and category, styled by severity.
 *
 * The vocabulary here has to match what the classifier is prompted for
 * (`URGENCIES` and `CATEGORIES` in manodhvani/pipeline/classification.py).
 * This component previously keyed its colours off 'High'/'Medium'/'Low' and
 * its icons off 'Medical Emergency', none of which the API ever returns, so
 * every report fell through to the grey default.
 */

interface UrgencyAnalysisProps {
  urgencyLevel: string;
  category: string;
  summary?: string;
}

type Palette = { bg: string; text: string; bar: string; width: string };

// Ordered most severe first; the index drives the meter's aria-valuenow.
const URGENCY_ORDER = ['critical', 'high', 'moderate', 'low', 'non_emergency'];

const URGENCY_STYLES: Record<string, Palette> = {
  critical: { bg: 'bg-red-50', text: 'text-red-700', bar: 'bg-red-600', width: 'w-full' },
  high: { bg: 'bg-orange-50', text: 'text-orange-700', bar: 'bg-orange-500', width: 'w-4/5' },
  moderate: { bg: 'bg-yellow-50', text: 'text-yellow-700', bar: 'bg-yellow-500', width: 'w-3/5' },
  low: { bg: 'bg-green-50', text: 'text-green-700', bar: 'bg-green-500', width: 'w-2/5' },
  non_emergency: { bg: 'bg-gray-50', text: 'text-gray-600', bar: 'bg-gray-400', width: 'w-1/5' },
};

const FALLBACK: Palette = {
  bg: 'bg-gray-50',
  text: 'text-gray-600',
  bar: 'bg-gray-400',
  width: 'w-1/5',
};

const CATEGORY_ICONS: Record<string, string> = {
  fire: '🔥',
  medical_emergency: '🏥',
  accident: '🚗',
  theft: '🕵️',
  street_violence: '⚠️',
  domestic_violence: '🏠',
  cyber_fraud: '💻',
  other: '🚨',
  unclassified: '❓',
};

/** `medical_emergency` -> `Medical emergency`. */
function humanise(value: string): string {
  if (!value) return 'Unknown';
  const spaced = value.replace(/_/g, ' ');
  return spaced.charAt(0).toUpperCase() + spaced.slice(1);
}

export default function UrgencyAnalysis({
  urgencyLevel,
  category,
  summary,
}: UrgencyAnalysisProps) {
  const style = URGENCY_STYLES[urgencyLevel] ?? FALLBACK;
  const rank = URGENCY_ORDER.indexOf(urgencyLevel);
  // 5 for critical down to 1 for non_emergency; 0 when the value is unknown.
  const severity = rank === -1 ? 0 : URGENCY_ORDER.length - rank;
  const icon = CATEGORY_ICONS[category] ?? CATEGORY_ICONS.other;

  return (
    <div className="bg-white dark:bg-gray-800 shadow rounded-lg p-6">
      <h3 className="text-lg font-medium text-gray-900 dark:text-white mb-4">
        Urgency Assessment
      </h3>

      <div className={`${style.bg} rounded-md p-4 mb-4`}>
        <div className="flex items-center justify-between">
          <span className="text-sm font-medium text-gray-600">Urgency</span>
          <span className={`text-lg font-bold ${style.text}`}>
            {humanise(urgencyLevel)}
          </span>
        </div>
        <div
          className="mt-2 h-2 w-full rounded-full bg-gray-200"
          role="meter"
          aria-label="Urgency"
          aria-valuenow={severity}
          aria-valuemin={0}
          aria-valuemax={URGENCY_ORDER.length}
          aria-valuetext={humanise(urgencyLevel)}
        >
          <div className={`h-2 rounded-full ${style.bar} ${style.width}`} />
        </div>
      </div>

      <div className="flex items-center space-x-2">
        <span className="text-2xl" aria-hidden="true">
          {icon}
        </span>
        <div>
          <div className="text-sm text-gray-500">Category</div>
          <div className="font-medium text-gray-900 dark:text-white">
            {humanise(category)}
          </div>
        </div>
      </div>

      {summary && (
        <p className="mt-4 text-sm text-gray-700 dark:text-gray-300 border-t pt-3">
          {summary}
        </p>
      )}
    </div>
  );
}
