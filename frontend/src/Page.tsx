import { useState } from "react";
import type { Artifact } from "./api";
import { useData } from "./useData";

interface Info {
  needs_internet: boolean;
  revision: string;
}

/**
 * A page the agent wrote, in a frame that cannot reach the app or its API.
 * Every version of a page starts over, so permission given to one never
 * applies to another, not even for a single render.
 */
export default function Page(props: { file: Artifact; local: boolean }) {
  const { id, revision } = props.file;
  return <PageVersion key={`${id}:${revision}`} {...props} />;
}

function PageVersion({ file, local }: { file: Artifact; local: boolean }) {
  // The exact contents the person allowed; the server checks it again.
  const [allowed, setAllowed] = useState("");
  const internet = !!allowed;
  const [source, setSource] = useState<string | null>(null);
  const info = useData<Info>(`/artifacts/${file.id}/page-info`, file.revision);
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
            {!info.error && (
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
            )}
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
              <button
                type="button"
                onClick={() => setAllowed(info.data!.revision)}
              >
                Allow internet for this page
              </button>
            )}
          </div>
        )}
        {info.error ? (
          <p className="problem">{info.error}</p>
        ) : source === null ? (
          <iframe
            key={allowed}
            title={title}
            sandbox="allow-scripts"
            referrerPolicy="no-referrer"
            src={`/api/v1/artifacts/${file.id}/page${internet ? `?network=${allowed}` : ""}`}
          />
        ) : (
          <pre>{source}</pre>
        )}
      </div>
    </div>
  );
}
