import { published, repo } from "./files.ts";
import { protocol, type Task } from "./tasks.ts";

export const display = (v: Task["target"][string]) => (Array.isArray(v) ? v.join(", ") : String(v));
const settings = (values: Task["target"]) =>
  Object.entries(values)
    .map(([k, v]) => k.replaceAll("_", " ") + " = " + display(v))
    .join(", ");
export const subjectURL = (t: Task) => published + "benchmarks/" + t.path.slice(0, -3) + "/";
const comparison = (t: Task) =>
  t.compare.replace(/\]\((#[\w.-]+)\)/g, "](" + subjectURL(t) + "$1)");

function references(t: Task) {
  const groups = Object.groupBy(Object.values(t.sources), (s) => s.arxiv);
  return Object.entries(groups)
    .map(
      ([version, items]) =>
        items!.map((s) => s.panel).join(", ") + " · https://arxiv.org/abs/" + version,
    )
    .join("\n");
}
export function discussion(key: string, t: Task) {
  if (t.issue) return repo + "/issues/" + t.issue;
  const title = `[${key}] ${t.subject} — ${Object.values(t.sources)[0].panel}`;
  const claim = `[${key}](${published}benchmarks/queue/#task-${key}) · ${references(t)}

${comparison(t)}

Target · ${settings(t.target)}
Observe · ${t.observables.join(", ")}`;
  return (
    repo + "/issues/new?" + new URLSearchParams({ template: "reproduction.yml", title, claim })
  );
}

export function prompt(key: string, t: Task) {
  if (t.deferred) throw new Error(`${key} is deferred. ${t.deferred}`);
  return `Prepare a draft pull request for ${repo}.
Task ${key} · ${t.subject} · ${t.observables.join(", ")}
${published}benchmarks/queue/#task-${key}

${comparison(t)}
${references(t)}
${t.baseline ? "Saved · " + settings(t.baseline) + "\n" : ""}Target · ${settings(t.target)}
Current comparison · ${subjectURL(t)}#${t.anchor}
${t.issue ? "Discussion · " + discussion(key, t) + "\n" : ""}
Read AGENTS.md, docs/benchmarks/protocol.yml, and docs/benchmarks/${t.path.slice(0, -3)}.yml, and check existing submissions first.
${protocol.needs[t.needs].evidence}
${t.needs === "compute" ? "Ask before running a simulation; time a small case first and use a batch job for runs exceeding about a minute." : "Use existing evidence and ask before running a simulation."}
Compare one claim with units and uncertainty where relevant, flag smaller systems and inferred settings, verify the independence of the reference, and keep data that disagree. If no citable evidence is available, stop and state what is missing.

On a branch, add benchmarks/contributions/${key}-<short-slug>.yml following benchmarks/contributions/README.md with task, evidence, comparison, and limits. Ask whom to credit publicly and leave the verdict to a reviewer.
Run npm --prefix docs run build with the docs dependencies installed, then show me the diff, results, and draft PR. Push and open the PR with the task ID in its title only after I approve.`;
}
