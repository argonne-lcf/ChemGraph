import { useEffect, useState } from "react";
import type { Artifact } from "./api";
import { parseCsv } from "./geometry";
import RichText from "./RichText";

const LIMIT = 2_000_000;

function useText(file: Artifact) {
  const [text, setText] = useState<string | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    setText(null);
    setError("");
    if (file.size > LIMIT) {
      setError("This file is too large to show here. Download it instead.");
      return;
    }
    const controller = new AbortController();
    fetch(file.url, { signal: controller.signal })
      .then((response) => {
        if (!response.ok) throw new Error();
        return response.text();
      })
      .then(setText)
      .catch(() => {
        if (!controller.signal.aborted)
          setError("This file could not be opened.");
      });
    return () => controller.abort();
  }, [file.id, file.revision]);
  return { text, error };
}

export function Table({ file }: { file: Artifact }) {
  const { text, error } = useText(file);
  if (error) return <p className="problem">{error}</p>;
  if (text === null) return <p className="quiet">Loading the table…</p>;
  const rows = parseCsv(text, 1001);
  // Some tables start with data rather than column names.
  const numeric = (value: string) =>
    value.trim() !== "" && !Number.isNaN(Number(value));
  const headed = !!rows.length && !rows[0].some(numeric);
  const body = headed ? rows.slice(1) : rows;
  return (
    <div className="stack">
      <div
        className="table-scroll"
        tabIndex={0}
        role="region"
        aria-label={file.name}
      >
        <table>
          {headed && (
            <thead>
              <tr>
                {rows[0].map((name, i) => (
                  <th key={i} scope="col">
                    {name}
                  </th>
                ))}
              </tr>
            </thead>
          )}
          <tbody>
            {body.slice(0, 1000).map((row, i) => (
              <tr key={i}>
                {row.map((value, j) => (
                  <td key={j} className={numeric(value) ? "number" : undefined}>
                    {value}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {rows.length > 1000 && (
        <p className="quiet">Showing the first 1,000 rows.</p>
      )}
      <Download file={file} />
    </div>
  );
}

export function Text({ file }: { file: Artifact }) {
  const { text, error } = useText(file);
  if (error) return <p className="problem">{error}</p>;
  if (text === null) return <p className="quiet">Loading the file…</p>;
  let shown = text;
  if (/\.json$/i.test(file.name))
    try {
      shown = JSON.stringify(JSON.parse(text), null, 2);
    } catch {
      // Show it as it is.
    }
  return (
    <div className="stack">
      {/\.md$/i.test(file.name) ? (
        <RichText>{shown}</RichText>
      ) : (
        <pre className="document">{shown}</pre>
      )}
      <Download file={file} />
    </div>
  );
}

export function Picture({ file }: { file: Artifact }) {
  return (
    <div className="stack">
      <img
        className="picture"
        // The address must change with the contents, or the old image stays.
        src={`${file.url}?inline=true&revision=${file.revision}`}
        alt={file.name.split("/").pop()}
      />
      <Download file={file} />
    </div>
  );
}

function Download({ file }: { file: Artifact }) {
  return (
    <div className="downloads">
      <a href={file.url} download>
        Download {file.name.split("/").pop()}
      </a>
    </div>
  );
}
