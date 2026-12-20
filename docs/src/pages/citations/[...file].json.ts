import { citationsIndex, recordCitation, softwareCitation } from "../../lib/citation.ts";
import { pages, tasks } from "../../lib/site.ts";

export function getStaticPaths() {
  const files: Record<string, unknown> = {
    index: citationsIndex(pages, tasks),
    gaussianx: softwareCitation(),
  };
  for (const page of Object.values(pages)) {
    files[page.slug] = recordCitation(page, tasks);
  }
  return Object.entries(files).map(([file, data]) => ({
    params: { file },
    props: { data },
  }));
}

export function GET({ props }: { props: { data: unknown } }) {
  return Response.json(props.data);
}
