import type { ReactNode } from "react";

import type { AsyncState } from "../hooks";

/** Loading and error states in one place, so each view only writes its happy path. */
export function Async<T>({
  state,
  what,
  children,
}: {
  state: AsyncState<T>;
  what: string;
  children: (data: T) => ReactNode;
}) {
  if (state.loading) return <p className="notice">Loading {what}…</p>;
  if (state.error) return <p className="notice error">{state.error}</p>;
  if (state.data === null) return null;
  return <>{children(state.data)}</>;
}
