import { z } from "zod";

const text = z.string().regex(/\S/);
const words = z.array(text);
const key = z.string().regex(/^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$/);
const strings = z.record(text, text);
const numberOrText = z.union([z.number(), text]);
const saved = z.strictObject({
  file: text,
  field: text,
  axis: z.int().nonnegative().optional(),
  where: z.record(text, numberOrText).optional(),
});
const measurement = z
  .strictObject({
    metric: text,
    local: z.union([numberOrText, saved]).optional(),
    paper: numberOrText.optional(),
  })
  .refine((value) => value.local !== undefined || value.paper !== undefined, "Missing measurement");

const plain = text.refine((s) => !/(<\/?[a-z][^>]*>|\]\(|{tag:)/i.test(s), "Use plain text");
const credit = z.strictObject({
  name: plain,
  github: z
    .string()
    .regex(/^[a-z\d]+(-[a-z\d]+)*$/i)
    .max(39)
    .nullish(),
  orcid: z
    .string()
    .regex(/^\d{4}-\d{4}-\d{4}-\d{3}[\dX]$/)
    .nullish(),
  affiliation: plain.nullish(),
});
export const contribution = z.strictObject({
  task: key,
  evidence: text,
  comparison: plain,
  limits: plain,
  contributors: z.array(credit).min(1).nullish(),
});
const setting = z.union([
  numberOrText,
  z.strictObject({ measurement: text, side: z.enum(["local", "paper"]) }),
]);
const settings = z.record(text, z.union([setting, z.array(setting).min(1)]));
const request = {
  needs: z.enum(["compute", "source", "data"]),
  target: settings,
  observables: words.min(1),
  proposed_by: z.array(credit).min(1).nullish(),
  baseline: settings.nullish(),
  issue: z.int().positive().nullish(),
  result: z
    .strictObject({
      outcome: key,
      evidence: z.url({ protocol: /^https$/ }),
      finding: text,
      limits: text.nullish(),
    })
    .nullish(),
};
const check = z.strictObject({
  ...request,
  page: key,
  anchor: text,
  compare: text,
  refs: words.min(1),
  tags: words.nullish(),
});
export const queue = z.strictObject({
  title: text,
  intro: text,
  runs: z.record(key, check.extend({ deferred: text.optional() })),
  checks: z.record(key, check),
});

const source = z
  .strictObject({ file: text, commit: text, measurement: text, submission: text })
  .partial();
const tagged = { tags: words.optional(), refs: words.optional(), limits: words.optional() };
const cited = { ...tagged, sources: z.array(source).optional() };
const finding = z.strictObject({
  ...cited,
  id: z.string().regex(/^\S+$/),
  note: text,
  body: text.optional(),
  collapsed: z.boolean().optional(),
  parts: z
    .array(
      z.strictObject({
        ...cited,
        body: text,
        key: text.optional(),
        title: text.optional(),
        role: text.optional(),
      }),
    )
    .optional(),
  question: z.strictObject({ ...request, id: key }).optional(),
  next_check: text.optional(),
  followup: text.optional(),
});
const appRef = z.strictObject({
  id: z
    .string()
    .regex(/^APP-\d{6}-\d{4}(?:v[1-9]\d*)?$/)
    .optional(),
  repo_url: z.url({ protocol: /^https$/ }),
  tag: text,
  release_url: z.url({ protocol: /^https$/ }).optional(),
  app_publication_id: z
    .string()
    .regex(/^app-v1:sha256:[0-9a-f]{64}$/)
    .optional(),
});
const paper = z.strictObject({
  arxiv: z.string().regex(/^\d{4}\.\d{4,5}v[1-9]\d*$/),
  authors: text,
  comparison: text,
  coverage: text,
  tags: words,
  anchor: text.optional(),
  references: strings.optional(),
  panels: z.record(text, words).optional(),
  app: appRef.optional(),
});
const implementation = z
  .strictObject({ method: text, modules: words, compute: text, code: strings })
  .partial();
const theory = z.strictObject({
  label: text,
  model: text,
  method: text,
  origin: z.enum(["gaussianx", "authors", "independent"]),
});
const prediction = z.strictObject({
  implementation: key,
  image: text,
  alt: text,
  result: text,
  coverage: z.enum(["compared", "partial", "reference", "theory"]),
});
const plot = z.strictObject({
  axes: words.min(1).max(2),
  by: words.optional(),
  mark: z.enum(["point", "cell"]).optional(),
  cell_size: z.tuple([z.number().positive(), z.number().positive()]).optional(),
  color_domain: z.enum(["signed", "nonnegative"]).optional(),
  symlog: z.number().positive().optional(),
  reverse_y: z.boolean().optional(),
  inversion: z.boolean().optional(),
  observables: words.optional(),
});
const experiment = {
  id: key,
  observation: text,
  compare: text,
  target: z.record(text, numberOrText),
  theories: z.record(key, prediction),
  resources: strings.optional(),
  needs: request.needs.optional(),
};
// The two evidence types have different inputs. Keep the distinction in JSON Schema too.
const task = z.union([
  z.strictObject({ ...experiment, evidence: z.literal("visual"), observables: words.min(1) }),
  z.strictObject({
    ...experiment,
    evidence: z.literal("measurements").optional(),
    data: text,
    coordinates: strings.optional(),
    plots: z.array(plot).optional(),
    diagnostics: z
      .record(text, z.strictObject({ label: text, source: z.enum(["experiment", "prediction"]) }))
      .optional(),
  }),
]);
const figure = z
  .strictObject({
    paper: z
      .strictObject({
        image: text,
        alt: text,
        ref: text,
        source: text,
        caption: text.optional(),
        panels: words.optional(),
      })
      .optional(),
    calculation: z
      .strictObject({
        image: text,
        alt: text,
        label: text.optional(),
        implementation: key.optional(),
      })
      .optional(),
    task: task.optional(),
    result: text.optional(),
    details: z.array(z.strictObject({ title: text, body: text })).optional(),
  })
  .refine((f) => !f.paper || f.task || f.paper.caption, "Missing paper caption");
const table = z.strictObject({
  id: text,
  guide: text,
  columns: words,
  rows: z.array(z.array(z.union([z.string(), z.number()]))),
  refs: words.optional(),
  row_headers: z.int().optional(),
  align: z.array(z.enum(["left", "center", "right"])).optional(),
});
const ledger = z.strictObject({
  rows: z.array(
    z
      .object({ ...tagged, id: text.optional(), item: text.optional(), detail: text.optional() })
      .catchall(z.union([text, words])),
  ),
  columns: strings.optional(),
  guide: text.optional(),
});
const body = {
  section: text,
  figure,
  table,
  ledger,
  caption: z.strictObject({ source: text, ref: text, text }),
  gallery: z.array(
    z.strictObject({
      path: text,
      alt: text,
      description: text,
      link: text.optional(),
      coverage: text.optional(),
    }),
  ),
  divider: z.boolean(),
  text,
};
const block = z
  .strictObject({
    ...body,
    id: text,
    level: z.union([z.literal(2), z.literal(3), z.literal(4)]),
    coverage: text,
  })
  .partial()
  .refine(
    (b) => Object.keys(body).filter((k) => k in b).length === 1,
    "Use one content type per block",
  );
const setup = z.strictObject({
  name: text,
  settings: text.optional(),
  modules: text.optional(),
  compute: text.optional(),
});
const comparison = z.strictObject({
  rows: z.array(
    z.strictObject({ target: text, calculation: text, limits: text, coverage: text.optional() }),
  ),
  order: z.number().optional(),
  heading: text.optional(),
  section: text.optional(),
  target_label: text.optional(),
  footer: text.optional(),
});
const audit = z.strictObject({
  // Astro reads unquoted YAML dates as Date objects. The CLI reads ISO strings.
  date: z.preprocess((v) => (v instanceof Date ? v.toISOString().slice(0, 10) : v), z.iso.date()),
  by: text,
  verdict: z.enum(["passed", "findings"]),
  report: z.url({ protocol: /^https$/ }),
  digest: z.string().regex(/^sha256:[0-9a-f]{16}$/),
});
export const subject = z.strictObject({
  title: text,
  illustration: text,
  label: text,
  citation: text,
  papers: z.array(paper),
  results: z.array(block),
  methods: z.array(z.union([setup, block])),
  nav_title: text.optional(),
  experiment_group: text.optional(),
  conventions: text.optional(),
  implementations: z.record(key, implementation).optional(),
  source_data: strings.optional(),
  /** A file under benchmarks/ with the settings, limits and numbers left out of the page. */
  details: text.optional(),
  theories: z.record(key, theory).optional(),
  nav_order: z.number().optional(),
  order: z.number().optional(),
  hamiltonian: text.optional(),
  intro: text.optional(),
  subtitle: text.optional(),
  scope_note: text.optional(),
  audit: audit.optional(),
  measurements: z.record(text, measurement).optional(),
  notes: z.array(finding).optional(),
  comparison: comparison.optional(),
});

export type Subject = z.infer<typeof subject>;
export type Setup = z.infer<typeof setup>;
export type Block = z.infer<typeof block>;
export type Finding = z.infer<typeof finding>;
export type Row = z.infer<typeof ledger>["rows"][number];
export type Saved = z.infer<typeof saved>;
export type Figure = z.infer<typeof figure>;
export type TheoryTask = z.infer<typeof task>;
export type Plot = z.infer<typeof plot>;
export type Question = NonNullable<Finding["question"]>;
export type Submission = z.infer<typeof contribution>;
export type Queue = z.infer<typeof queue>;
