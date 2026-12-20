import { getCollection } from "astro:content";
import { catalog } from "./catalog.ts";
import { buildQueue } from "./tasks.ts";
import { reports as costReports } from "./costs.ts";
import { buildIndex } from "./search.ts";

export const pages = await catalog(await getCollection("subjects"));
export const reports = costReports(pages);
export const queueData = buildQueue(pages);
export const tasks = queueData.tasks;
export const index = buildIndex(pages, tasks);
