import { useState } from "react";
import type { Capabilities, ModelGroup } from "./api";

const OTHER = "\u0000other";

/** Models grouped by provider in local mode, or the administrator's list. */
export default function ModelPicker({
  value,
  onChange,
  disabled,
  capabilities,
  groups,
  recent,
}: {
  value: string;
  onChange: (model: string) => void;
  disabled: boolean;
  capabilities: Capabilities | null;
  groups: ModelGroup[];
  /** Models typed in earlier conversations. */
  recent: string[];
}) {
  const [typing, setTyping] = useState(false);
  if (typing && !disabled)
    return (
      <form
        className="model-custom"
        onSubmit={(event) => {
          event.preventDefault();
          const name = String(
            new FormData(event.currentTarget).get("m"),
          ).trim();
          if (name) onChange(name);
          setTyping(false);
        }}
      >
        <label>
          Model
          <input
            name="m"
            autoFocus
            spellCheck={false}
            autoComplete="off"
            placeholder="Name, or argo:name"
          />
        </label>
        <button type="submit">Use</button>
      </form>
    );
  const listed = capabilities?.local
    ? groups.flatMap((group) => group.models)
    : capabilities?.models || [];
  const typed = recent.filter((name) => !listed.includes(name));
  return (
    <label>
      Model
      <select
        value={value}
        disabled={disabled}
        onChange={(event) =>
          event.target.value === OTHER
            ? setTyping(true)
            : onChange(event.target.value)
        }
      >
        {!value && <option value="">Choose a model</option>}
        {value &&
          !listed.includes(value) &&
          !(capabilities?.local && typed.includes(value)) && (
            <option>{value}</option>
          )}
        {capabilities?.local ? (
          <>
            {groups
              .filter((group) => group.models.length)
              .map((group) => (
                <optgroup key={group.id} label={group.label}>
                  {group.models.map((model) => (
                    <option key={model}>{model}</option>
                  ))}
                </optgroup>
              ))}
            {!!typed.length && (
              <optgroup label="Used before">
                {typed.map((model) => (
                  <option key={model}>{model}</option>
                ))}
              </optgroup>
            )}
            <option value={OTHER}>Another model…</option>
          </>
        ) : (
          listed.map((model) => {
            const off =
              capabilities?.model_status?.[model]?.configured === false;
            return (
              <option key={model} value={model} disabled={off}>
                {model}
                {off ? " (unavailable)" : ""}
              </option>
            );
          })
        )}
      </select>
    </label>
  );
}
