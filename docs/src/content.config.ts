import { defineCollection } from "astro:content";
import { glob } from "astro/loaders";
import { docsLoader } from "@astrojs/starlight/loaders";
import { docsSchema } from "@astrojs/starlight/schema";
import { subject } from "./lib/schema.ts";

export const collections = {
  docs: defineCollection({ loader: docsLoader(), schema: docsSchema() }),
  subjects: defineCollection({
    loader: glob({
      base: "./benchmarks",
      pattern: "*/*.yml",
      generateId: ({ entry }) => entry.replace(/\.yml$/, ""),
    }),
    schema: subject,
  }),
};
