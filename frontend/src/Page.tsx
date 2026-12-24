import { useEffect, useState } from "react";
import type { Artifact } from "./api";
import { useData } from "./useData";

/** A page the agent wrote, in a frame that cannot reach the app or its API. */
export default function Page({
  file,
  local,
}: {
  file: Artifact;
  local: boolean;
}) {
  const [internet, setInternet] = useState(false);
  const [source, setSource] = useState<string | null>(null);
  const info = useData<{ needs_internet: boolean }>(
    `/artifacts/${file.id}/page-info`,
    String(file.size),
  );
  useEffect(() => {
    setInternet(false);
    setSource(null);
  }, [file.id]);
  const title = file.name.split("/").pop()!;
  return (
    <div className="stack">
      <div className="page-frame">
        <div className="page-bar">
          <span>
            {internet
              ? "Page written by the agent. It can use the internet."
              : "Page written by the agent. It has no network access."}
          </span>
          <span className="links">
            <button
              type="button"
              className="link"
              onClick={() => {
                if (source !== null) return setSource(null);
                fetch(file.url)
                  .then((response) => response.text())
                  .then(setSource)
                  .catch(() => setSource("The source could not be loaded."));
              }}
            >
              {source === null ? "View source" : "View page"}
            </button>
            <a href={file.url} download>
              Download
            </a>
          </span>
        </div>
        {info.data?.needs_internet && !internet && (
          <div className="page-consent">
            <span>
              This page loads files from other websites, so parts of it may be
              missing.
              {local &&
                " If you allow that, it could also send out the data it contains."}
            </span>
            {local && (
              <button type="button" onClick={() => setInternet(true)}>
                Allow internet for this page
              </button>
            )}
          </div>
        )}
        {source === null ? (
          <iframe
            key={`${file.id}${file.size}${internet}`}
            title={title}
            sandbox="allow-scripts"
            referrerPolicy="no-referrer"
            src={`/api/v1/artifacts/${file.id}/page${internet ? "?network=true" : ""}`}
          />
        ) : (
          <pre>{source}</pre>
        )}
      </div>
    </div>
  );
}
