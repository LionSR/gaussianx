import { getCollection } from "astro:content";
import { catalog, overview } from "./catalog.ts";
import { buildQueue } from "./tasks.ts";
import { reports as costReports } from "./costs.ts";
import { buildIndex } from "./search.ts";

export const pages = await catalog(await getCollection("subjects"));
/** The benchmark topics with their systems, in the order of the sidebar. */
export const topics = Object.entries(overview.groups)
  .map(([name, group]) => ({
    ...group,
    systems: Object.values(pages).filter((page) => page.slug.startsWith(name + "/")),
  }))
  .filter((topic) => topic.systems.length);
export const reports = costReports(pages);
export const queueData = buildQueue(pages);
export const tasks = queueData.tasks;
export const index = buildIndex(pages, tasks);
