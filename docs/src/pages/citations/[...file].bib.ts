import { allBibtex, recordCitation, softwareCitation } from "../../lib/citation.ts";
import { pages, tasks } from "../../lib/site.ts";

export function getStaticPaths() {
  const software = softwareCitation();
  const files: Record<string, string> = {
    gaussianx: software.bibtex + "\n",
    benchmarks: allBibtex(pages, tasks),
  };
  for (const page of Object.values(pages)) {
    files[page.slug] = recordCitation(page, tasks).bibtex + "\n";
  }
  return Object.entries(files).map(([file, content]) => ({
    params: { file },
    props: { content },
  }));
}

export function GET({ props }: { props: { content: string } }) {
  return new Response(props.content, {
    headers: { "Content-Type": "application/x-bibtex; charset=utf-8" },
  });
}
