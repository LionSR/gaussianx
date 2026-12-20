// The page, its evidence and all summary statistics are static. Only the
// readers who open an observable need the points or the graphics runtime.
(function () {
  function element(tag, text, cls) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (cls) node.className = cls;
    return node;
  }

  function options(label, items, change) {
    const group = element("span", undefined, "fig-options");
    group.setAttribute("role", "group");
    group.setAttribute("aria-label", label);
    for (const [key, name] of Object.entries(items)) {
      const button = element("button", name);
      button.type = "button";
      button.value = key;
      button.addEventListener("click", () => change(key));
      group.append(button);
    }
    return group;
  }

  // Fetch fixed releases with integrity checks, in dependency order. A failure
  // leaves both the printed comparison and the full numerical view available.
  function library(src, hash) {
    return new Promise((resolve, reject) => {
      const tag = document.createElement("script");
      tag.src = "https://cdn.jsdelivr.net/npm/" + src;
      tag.crossOrigin = "anonymous";
      tag.integrity = "sha384-" + hash;
      tag.onload = resolve;
      tag.onerror = reject;
      document.head.append(tag);
    });
  }

  let graphics;
  function loadGraphics() {
    graphics ??= library(
      "vega@6.4.0/build/vega.min.js",
      "VKdcJr3ZaBIJMbVcopTAI/JEuUkSY6qnwVu9iLuw0DnQ9gQ1JjsfZJhXFQAgNi43",
    )
      .then(() =>
        library(
          "vega-lite@6.5.0/build/vega-lite.min.js",
          "pV2l7nzmyxZh02knvUH7N8zvtyCYsYiGt+SsE/emG/dFiBI6G0YJZFZ2FzEX72P3",
        ),
      )
      .catch((err) => {
        graphics = null;
        throw err;
      });
    return graphics;
  }

  function number(x) {
    if (x == null) return "—";
    if (typeof x !== "number") return x;
    return Number(x.toPrecision(5)).toString().replaceAll("-", "−");
  }

  function measurement(p) {
    if (p.lo == null || p.hi == null) return number(p.value);
    return (
      number(p.value) +
      (p.lo === p.hi ? " ± " + number(p.lo) : " −" + number(p.lo) + " +" + number(p.hi))
    );
  }

  function diagnostic(a) {
    return a.diagnostic?.label ?? a.reason;
  }

  function finding(a) {
    if (a.finding === "within" || a.finding === "outside") {
      const result = a.finding === "within" ? "Within" : "Outside";
      return a.included ? result : result + " · Not in mean";
    }
    return diagnostic(a);
  }

  function flagged(a) {
    return a.finding === "inconclusive" && a.diagnostic?.source === "prediction";
  }

  function byPoint(points, axes, methods, intervals, selected) {
    const table = element("table", undefined, "fig-values");
    const header = table.createTHead().insertRow();
    const used = axes.map((_, i) => i).filter((i) => points.some((p) => p.x[i] != null));
    const reasons = new Set(points.flatMap((p) => Object.values(p.predictions).map(diagnostic)));
    const commonReason = reasons.size === 1 ? [...reasons][0] : "";
    const columns = used.length ? used.map((i) => axes[i]) : ["Measurement"];
    function column(name) {
      const th = element("th", name);
      th.scope = "col";
      header.append(th);
      return th;
    }
    for (const name of [...columns, "Experiment"]) column(name);
    for (const [key, name] of methods) {
      const th = column(name);
      if (key === selected) th.classList.add("is-selected");
      const n = points.reduce(
        (count, p) => {
          const state = p.predictions[key].finding;
          if (state === "inconclusive") count.unresolved++;
          if (state === "no_prediction") count.missing++;
          return count;
        },
        { unresolved: 0, missing: 0 },
      );
      const summary = [];
      if (intervals.has(key)) summary.push(intervals.get(key) + " within interval");
      if (n.unresolved && !commonReason) summary.push(n.unresolved + " inconclusive");
      if (n.missing && !commonReason) summary.push(n.missing + " missing");
      if (summary.length) th.append(element("small", summary.join(", ")));
    }
    const body = table.createTBody();
    for (const p of points) {
      const tr = body.insertRow();
      const labels = used.length ? used.map((i) => number(p.x[i])) : [p.id];
      for (const [j, value] of labels.entries()) {
        const td = tr.insertCell();
        td.dataset.label = columns[j];
        td.textContent = value;
      }
      const obs = tr.insertCell();
      obs.dataset.label = "Experiment";
      obs.textContent = measurement(p);
      obs.title = p.id;
      for (const key of methods.keys()) {
        const a = p.predictions[key];
        const td = tr.insertCell();
        td.dataset.label = methods.get(key);
        if (key === selected) td.classList.add("is-selected");
        td.textContent = number(a.prediction);
        if (a.se != null) td.append(" ± " + number(a.se));
        if (a.residual != null) {
          td.append(element("small", "Δ " + (a.residual > 0 ? "+" : "") + number(a.residual)));
        }
        if (!commonReason) td.append(element("small", finding(a)));
      }
    }
    const view = element("div", undefined, "fig-numbers");
    view.tabIndex = 0;
    view.setAttribute("role", "region");
    view.setAttribute("aria-label", "Measurements, calculations and signed differences");
    if (commonReason) view.append(element("div", commonReason, "fig-point-key"));
    view.append(table);
    return view;
  }

  function coordinateLabel(p, axes, indices) {
    return indices
      .filter((j) => p.x[j] != null)
      .map((j) => axes[j] + " = " + number(p.x[j]))
      .join(", ");
  }

  function settings(points, axes, fixed, change) {
    const groups = new Map();
    for (const p of points) {
      const key = JSON.stringify(fixed.map((i) => p.x[i]));
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(p);
    }
    const select = element("select", undefined, "fig-setting");
    select.setAttribute("aria-label", "Experimental setting");
    const slices = [...groups.values()];
    for (const [i, slice] of slices.entries()) {
      select.add(new Option(coordinateLabel(slice[0], axes, fixed), i));
    }
    select.addEventListener("change", change);
    return { select, current: () => slices[select.selectedIndex] };
  }

  function observationLabel(p, axes, theory, a) {
    const x =
      coordinateLabel(
        p,
        axes,
        axes.map((_, j) => j),
      ) || p.id;
    const label = x + "\nExperiment " + measurement(p);
    if (!a) return label;
    return (
      label +
      "\n" +
      theory +
      " " +
      number(a.prediction) +
      (a.se == null ? "" : " ± " + number(a.se)) +
      "\nΔ " +
      number(a.residual) +
      "\n" +
      finding(a)
    );
  }

  function profile(values, xTitle, residual, { ink, muted, blue, rust }) {
    const y = (field) => ({
      field,
      type: "quantitative",
      scale: { zero: residual },
      axis: { title: null, tickCount: 5, format: ".3~g" },
    });
    const layers = [
      {
        mark: { type: "rule", color: muted, opacity: 0.8 },
        transform: [{ filter: "isValid(datum.low) && isValid(datum.high)" }],
        encoding: { y: y("low"), y2: { field: "high" } },
      },
      {
        mark: { type: "point", color: ink, size: 33, strokeWidth: 1.25, opacity: 1 },
        encoding: { y: y("y") },
      },
      {
        mark: { type: "point", filled: true, size: 52, opacity: 0.9 },
        transform: [{ filter: "isValid(datum.estimate)" }],
        encoding: {
          y: y("estimate"),
          color: { condition: { test: "datum.unresolved", value: rust }, value: blue },
          shape: { condition: { test: "datum.unresolved", value: "cross" }, value: "diamond" },
        },
      },
    ];
    // Experimental error bars about zero refer to actual differences only.
    if (residual)
      layers.unshift({
        mark: { type: "rule", color: muted, strokeWidth: 1 },
        encoding: { x: null, y: { datum: 0, type: "quantitative" } },
      });
    const singleton = values.every((p) => p.x === values[0].x);
    return {
      encoding: {
        x: {
          field: "x",
          type: "quantitative",
          scale: singleton ? { domain: [values[0].x - 1, values[0].x + 1] } : { zero: false },
          axis: singleton
            ? { values: [values[0].x], title: xTitle }
            : { title: xTitle, tickCount: 4, format: ".3~g" },
        },
      },
      layer: layers,
    };
  }

  // Draw measured cells only. Neither a missing position nor a missing
  // calculation specifies a zero. The same colour represents the same value.
  function plane(values, titles, residual, { ink, blue, rust }, chart) {
    const peak = Math.max(...values.map((v) => Math.abs(v.estimate ?? 0))) || 1;
    const positive = !residual && chart.color_domain === "nonnegative";
    const scale = positive
      ? { domain: [0, peak], scheme: { name: "viridis", extent: [0.07, 0.95] } }
      : { domain: [-peak, 0, peak], range: [blue, "#fff", rust], interpolate: "rgb" };
    // Tick labels stay in physical units, also on the signed residual map.
    let ticks = positive ? undefined : scale.domain;
    if (chart.symlog) {
      scale.type = "symlog";
      scale.constant = chart.symlog;
      const step = Math.log1p(peak / chart.symlog) / 2;
      const mid = Number((chart.symlog * Math.expm1(step)).toPrecision(1));
      ticks = positive ? [0, mid, peak] : [-peak, -mid, 0, mid, peak];
      if (positive && mid >= 4 * chart.symlog) ticks.splice(1, 0, chart.symlog);
    }
    const sizes = chart.cell_size;
    // Include every measured location in both views, even an empty boundary cell.
    const domain = ["x", "row"].map((field, dim) => {
      const positions = values.map((v) => v[field]);
      const lo = Math.min(...positions),
        hi = Math.max(...positions);
      const pad = sizes ? sizes[dim] / 2 : hi === lo ? 0.5 : 0;
      return [lo - pad, hi + pad];
    });
    const position = (field, dim) => ({
      field,
      type: "quantitative",
      scale: {
        domain: domain[dim],
        zero: false,
        nice: false,
        padding: sizes ? 0 : 5,
        reverse: !!chart.reverse_y && dim === 1,
      },
      axis: { title: titles[dim], tickMinStep: sizes?.[dim], tickCount: 5, grid: false },
    });
    const extent = sizes
      ? {
          x: position("left", 0),
          x2: { field: "right" },
          y: position("bottom", 1),
          y2: { field: "top" },
        }
      : {};
    return {
      encoding: { x: position("x", 0), y: position("row", 1) },
      layer: [
        {
          mark: {
            type: sizes ? "rect" : "circle",
            stroke: ink,
            strokeOpacity: 0.35,
            strokeWidth: 0.6,
            opacity: 1,
            ...(sizes ? {} : { size: 50 }),
          },
          transform: [{ filter: "isValid(datum.estimate)" }],
          encoding: {
            ...extent,
            color: {
              field: "estimate",
              type: "quantitative",
              scale,
              legend: {
                orient: "bottom",
                direction: "horizontal",
                labelColor: ink,
                title: residual ? "Prediction − experiment" : null,
                titleColor: ink,
                values: ticks,
                format: ".3~g",
                gradientThickness: 9,
              },
            },
          },
        },
        {
          mark: {
            type: "point",
            shape: "cross",
            size: 18,
            fill: "#111",
            stroke: "white",
            opacity: 1,
            strokeWidth: 0.6,
          },
          transform: [{ filter: "datum.unresolved && isValid(datum.estimate)" }],
        },
      ],
    };
  }

  // One scale per observable and experimental setting, shared by every theory.
  function specification(points, axes, methods, residual, width, chart) {
    const style = getComputedStyle(document.body);
    const color = (key) => style.getPropertyValue("--" + key).trim();
    const ink = color("sl-color-text"),
      muted = color("muted");
    const palette = { ink, muted, blue: color("blue"), rust: color("rust") };
    const [ix, iy] = chart.axes;
    const map = iy !== undefined;
    const panels =
      (map && !residual) || !methods.size ? new Map([[null, "Experiment"], ...methods]) : methods;
    const labels = [...panels.values()];
    const limit = Math.max(1, Math.floor(width / 238));
    const columns = Math.ceil(panels.size / Math.ceil(panels.size / limit));
    const panelWidth = Math.max(110, Math.floor((width - 100) / columns - 20));
    const measuredX = points.every((p) => typeof p.x[ix] === "number");
    // Both displacements represent the same observation. Only the plot expands them.
    const displayed = chart.inversion
      ? points.flatMap((p) => {
          if (p.x[ix] === 0 && p.x[iy] === 0) return [p];
          const x = p.x.slice();
          x[ix] *= -1;
          x[iy] *= -1;
          return [p, { ...p, x }];
        })
      : points;
    const values = displayed.flatMap((p, i) =>
      [...panels].map(([key, theory], panel) => {
        const a = key === null ? null : p.predictions[key];
        const estimate = a ? (residual ? a.residual : a.prediction) : map ? p.value : null;
        const x = measuredX ? p.x[ix] : i + 1;
        const item = {
          panel,
          x,
          estimate,
          label: observationLabel(p, axes, theory, a),
          unresolved: a != null && flagged(a),
        };
        if (map) {
          const row = p.x[iy];
          if (!chart.cell_size) return { ...item, row };
          const [dx, dy] = chart.cell_size;
          return {
            ...item,
            row,
            left: x - dx / 2,
            right: x + dx / 2,
            bottom: row - dy / 2,
            top: row + dy / 2,
          };
        }
        if (residual && estimate == null) return { ...item, y: null, low: null, high: null };
        const y = residual ? 0 : p.value;
        return {
          ...item,
          y,
          low: p.lo == null ? null : y - p.lo,
          high: p.hi == null ? null : y + p.hi,
        };
      }),
    );
    const spec = map
      ? plane(
          values,
          chart.axes.map((i) => axes[i]),
          residual,
          palette,
          chart,
        )
      : profile(values, measuredX ? axes[ix] : "Measurement", residual, palette);
    const w = map ? Math.min(panelWidth, 230) : panelWidth;
    const label = { field: "label", type: "nominal" };
    return {
      $schema: "https://vega.github.io/schema/vega-lite/v6.json",
      background: "transparent",
      padding: 2,
      data: { values },
      facet: {
        field: "panel",
        type: "ordinal",
        header: {
          title: null,
          labelExpr: JSON.stringify(labels) + "[datum.value]",
          labelLimit: w + 18,
          labelFontSize: 12,
          labelColor: ink,
          labelFontWeight: 550,
        },
      },
      columns,
      spacing: 20,
      spec: {
        ...spec,
        width: w,
        height: map ? w : 134,
        encoding: { ...spec.encoding, description: label, tooltip: label },
      },
      resolve: { scale: { x: "shared", y: "shared", color: "shared" } },
      config: {
        font: "system-ui",
        view: { stroke: null },
        axis: {
          labelFontSize: 11,
          titleFontSize: 12,
          labelColor: muted,
          titleColor: ink,
          titleFontWeight: 400,
          labelPadding: 5,
          domainColor: muted,
          tickColor: muted,
          grid: false,
        },
        axisY: { grid: true, gridColor: muted, gridOpacity: 0.14 },
      },
    };
  }

  function inspect(host, points, axes, methods, intervals, chart = { axes: [0], by: [] }) {
    const help = element("div", undefined, "fig-point-key");
    const plot = element("div", undefined, "fig-point-chart");
    let mode = "values";
    let view;
    let version = 0;
    let size;
    const series = settings(points, axes, chart.by, draw);
    const map = chart.axes.length === 2;
    const buttons = options(
      "Inspect measurements",
      {
        values: "Values",
        residuals: "Residuals",
        numbers: "Numbers",
      },
      (key) => {
        selectMode(key);
        draw();
      },
    );
    selectMode(mode);
    const controls = element("div", undefined, "fig-point-controls");
    controls.append(buttons, series.select, help);
    host.replaceChildren(controls, plot);

    function selectMode(key) {
      mode = key;
      for (const button of buttons.children) {
        button.setAttribute("aria-pressed", String(button.value === mode));
      }
    }

    const theory = host.closest("[data-task]").querySelector("select.fig-theory");

    function numbers() {
      series.select.hidden = true;
      help.textContent = chart.inversion
        ? "Opposite displacements count once. Δ is prediction minus experiment."
        : "All settings. Δ is prediction minus experiment.";
      // Keep the experiment and the chosen prediction adjacent even in a wide table.
      const key = theory?.value;
      const order = methods.has(key) ? new Map([[key, methods.get(key)], ...methods]) : methods;
      const top = plot.querySelector(".fig-numbers")?.scrollTop ?? 0;
      const table = byPoint(points, axes, order, intervals, key);
      plot.replaceChildren(table);
      table.scrollTop = top;
    }

    async function draw() {
      const current = ++version;
      view?.finalize();
      view = null;
      if (mode === "numbers") return numbers();
      const slice = series.current();
      const visible = new Map(
        [...methods].filter(([key]) => slice.some((p) => p.predictions[key].prediction != null)),
      );
      buttons.querySelector('[value="residuals"]').disabled = !visible.size;
      if (!visible.size && mode === "residuals") selectMode("values");
      const estimates = slice
        .flatMap((p) => Object.values(p.predictions))
        .filter((a) => a.prediction != null);
      const warnings = new Set(estimates.filter(flagged).map(diagnostic));
      const legend = [];
      if (chart.inversion) legend.push("Opposite displacements count once");
      if (chart.symlog) legend.push("Symmetric log scale · transition at " + chart.symlog);
      if (!visible.size) legend.push("No predictions at these settings");
      else if (!map) {
        legend.push("○ Experiment");
        if (estimates.some((a) => !flagged(a))) legend.push("◆ Theory");
      }
      if (warnings.size)
        legend.push("+ " + (warnings.size === 1 ? [...warnings][0] : "Inconclusive"));
      if (mode === "residuals" && !map) legend.push("Prediction − experiment");
      if (slice.every((p) => p.lo == null || p.hi == null))
        legend.push("No experimental intervals reported");
      help.textContent = legend.join("   ");
      series.select.hidden = series.select.length < 2;
      plot.textContent = "Loading plot…";
      try {
        await loadGraphics();
        if (current !== version || !host.isConnected) return;
        const spec = specification(
          slice,
          axes,
          visible,
          mode === "residuals",
          host.clientWidth,
          chart,
        );
        const runtime = window.vega.parse(window.vegaLite.compile(spec).spec);
        plot.replaceChildren();
        view = new window.vega.View(runtime, { renderer: "svg", hover: false }).initialize(plot);
        await view.runAsync();
      } catch {
        if (current !== version) return;
        view?.finalize();
        view = null;
        selectMode("numbers");
        numbers();
        help.prepend("Plot unavailable. ");
      }
    }

    // Only reflow a plot if its container width or the reading theme changed.
    const resize = new ResizeObserver(([entry]) => {
      const width = Math.floor(entry.contentRect.width);
      if (width > 0 && width !== size) {
        size = width;
        if (mode !== "numbers") draw();
      }
    });
    const theme = new MutationObserver(() => {
      if (mode !== "numbers") draw();
    });
    const follow = () => {
      if (mode === "numbers") numbers();
    };
    theory?.addEventListener("change", follow);
    resize.observe(host);
    theme.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    return () => {
      ++version;
      resize.disconnect();
      theme.disconnect();
      theory?.removeEventListener("change", follow);
      view?.finalize();
    };
  }

  function enable(section) {
    if (section.dataset.ready) return;
    section.dataset.ready = "1";
    const table = section.querySelector("table");
    // A method can have predictions but no score for any observable.
    const pair = section.closest("[data-task]");
    const methods = new Map(
      [...pair.querySelectorAll("[data-theory]")].map((note) => [
        note.dataset.theory,
        note.dataset.label,
      ]),
    );
    let data;
    const task = pair.dataset.task;
    const url = section.dataset.points;
    const columns = table.hasAttribute("data-theory-rows");
    const rows = [...table.tBodies[0].rows];
    table.querySelectorAll("[data-observable]").forEach((row, i) => {
      const heading = row.querySelector(columns ? "span" : "th");
      const cells = columns ? rows.map((tr) => tr.cells[row.cellIndex]) : [...row.cells];
      const button = element("button", row.dataset.observable, "fig-observable");
      button.type = "button";
      button.setAttribute("aria-expanded", "false");
      const id = task + "-points-" + i;
      button.setAttribute("aria-controls", id);
      heading.replaceChildren(button);
      const extra = element("tr", undefined, "fig-points");
      extra.hidden = true;
      const cell = extra.insertCell();
      cell.colSpan = table.tHead.rows[0].cells.length;
      const host = element("div", undefined, "fig-point-view");
      host.id = id;
      cell.append(host);
      if (columns) table.tBodies[0].prepend(extra);
      else row.after(extra);
      let release;
      button.addEventListener("click", async () => {
        if (!extra.hidden) {
          release?.();
          host.replaceChildren();
          button.setAttribute("aria-expanded", "false");
          extra.hidden = true;
          return;
        }
        // A column inspection spans the whole table just below the headings.
        if (columns) {
          table.tHead.querySelector(".fig-observable[aria-expanded=true]")?.click();
        }
        extra.hidden = false;
        button.setAttribute("aria-expanded", "true");
        host.textContent = "Loading measurements…";
        try {
          data ??= fetch(url).then((response) => {
            if (!response.ok) throw new Error("Missing measurements");
            return response.json();
          });
          const payload = await data;
          if (extra.hidden || !host.isConnected) return;
          const points = payload.groups[row.dataset.observable];
          if (payload.task !== task || !points?.length) throw new Error("Mismatched measurements");
          release?.();
          const axes = [...payload.coordinates];
          if (axes.length) axes[0] = points[0].x_label || axes[0];
          const intervals = new Map(
            cells
              .filter((cell) => cell.hasAttribute("data-within"))
              .map((cell) => [cell.dataset.score, cell.dataset.within]),
          );
          release = inspect(
            host,
            points,
            axes,
            methods,
            intervals,
            payload.plots?.[row.dataset.observable],
          );
        } catch {
          data = null;
          host.textContent =
            "Cannot load these points. The source table is under Data and reproduction.";
        }
      });
      if (location.hash === "#" + id) {
        button.click();
        requestAnimationFrame(() => row.scrollIntoView({ block: "center" }));
      }
    });
  }

  document.querySelectorAll(".fig-scores[data-points]").forEach(enable);
})();
