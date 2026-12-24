import { useEffect, useState } from "react";
import { api, message } from "./api";

const cache = new Map<string, unknown>();

/**
 * Load JSON once per *version*. A file can be rewritten while its run is still
 * going, so callers include its size (or the run's file count) in the version.
 */
export function useData<T>(path: string | null, version = "") {
  const key = path && `${path}#${version}`;
  const [state, setState] = useState<{
    key: string | null;
    data?: T;
    error?: string;
  }>({ key: null });
  useEffect(() => {
    if (!path || !key || cache.has(key)) return;
    const controller = new AbortController();
    api<T>(path, { signal: controller.signal })
      .then((data) => {
        if (cache.size > 60) cache.delete(cache.keys().next().value!);
        cache.set(key, data);
        setState({ key, data });
      })
      .catch((error) => {
        if (!controller.signal.aborted)
          setState({ key, error: message(error) });
      });
    return () => controller.abort();
  }, [key]);
  if (key && cache.has(key))
    return { data: cache.get(key) as T, error: "", loading: false };
  const current = state.key === key ? state : undefined;
  return {
    data: current?.data,
    error: current?.error || "",
    loading: !!key && !current,
  };
}
