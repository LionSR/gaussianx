import { z } from "zod";
import { subject, queue, contribution } from "../../lib/schema.ts";
import { index, queueData, pages } from "../../lib/site.ts";

export function getStaticPaths() {
  const files: Record<string, unknown> = { "data.json": index, "queue.json": queueData };
  for (const [name, schema] of Object.entries({ subject, queue, contribution }))
    files[name + ".schema.json"] = z.toJSONSchema(schema, { reused: "ref" });
  for (const page of Object.values(pages))
    for (const task of page.experiments.values())
      if (task.points) files[task.point_file] = task.points;
  return Object.entries(files).map(([file, data]) => ({
    params: { file: file.slice(0, -5) },
    props: { data },
  }));
}
export function GET({ props }: { props: { data: unknown } }) {
  return Response.json(props.data);
}
