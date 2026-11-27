'use strict';

(() => {
  const byId = id => document.getElementById(id);
  const data = window.FLIGHT_DATA;
  if (!data || !data.flights || !data.bounds) {
    const warning = byId('error');
    warning.hidden = false;
    warning.textContent =
        'Flight data could not load. Keep the data folder beside this page when opening it offline.';
    return;
  }

  const canvas = byId('scene');
  const chart = byId('chart');
  const ctx = canvas.getContext('2d');
  const plot = chart.getContext('2d');
  const modes = byId('mode');
  const plants = byId('plant');
  const horizons = byId('horizon');
  const scrub = byId('scrub');
  const tubeToggle = byId('tube-toggle');
  const tubeScale = byId('tube-scale');
  const rigid = window.RIGID_FLIGHT;
  const labels = {
    rl: 'Unfiltered RL',
    contraction: 'Contraction PSF',
    open: 'Open-loop Lipschitz',
    euclidean: 'Same-feedback Euclidean',
    exact: 'Exact support MPC'
  };
  const methods =
      (data.methods ||
       []).map(item => typeof item === 'string' ? {id: item, label: labels[item]} : item);
  const ids = ['contraction', 'euclidean', 'open', 'exact', 'rl'].filter(id => data.flights[id]);
  for (const id of Object.keys(data.flights))
    if (!ids.includes(id))
      ids.push(id);
  const methodName = id => methods.find(m => m.id === id)?.label || labels[id] || id;
  const format = (n, digits = 2) => Number.isFinite(n) ? n.toFixed(digits) : '—';
  const percent = n =>
      Number.isFinite(n) ? (100 * n).toFixed(n === 0 || n === 1 ? 0 : 1) + '%' : '—';
  const clamp = (n, min, max) => Math.max(min, Math.min(max, n));
  const mix = (a, b, t) => a + (b - a) * t;
  const lerp = (a, b, t) => a.map((v, i) => mix(v, b[i], t));
  const add = (a, b) => a.map((v, i) => v + b[i]);
  const subtract = (a, b) => a.map((v, i) => v - b[i]);
  const times = (a, s) => a.map(v => v * s);
  const length = v => Math.hypot(...v);
  const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
  const cross =
      (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const unit = a => times(a, 1 / (length(a) || 1));
  const finitePoint = p =>
      Array.isArray(p) && p.length >= 3 && p.slice(0, 3).every(Number.isFinite);
  const bound = data.bounds;
  const middle = bound.map(([a, b]) => (a + b) / 2);

  const colors = {
    path: '#86f4bc',
    reference: '#ffd088',
    prediction: '#96dff3',
    breach: '#ff9b8c',
    text: '#d3e6e6'
  };
  let active = 'contraction', plant = rigid?.flights ? 'guarded' : 'outer',
      horizon = data.longHorizon?.horizon || data.horizon, step = 0, playing = false, last = null,
      frame = 0;
  const homeCamera = {yaw: .68, pitch: .36, zoom: 1};
  let camera = {...homeCamera};
  let dirty = true, lastDrawn = '';
  const pointers = new Map();
  let pinchDistance = 0, detail = false;
  function cases() {
    const available = plant === 'guarded' ? [rigid, rigid.longHorizon] :
        plant === 'unguarded'             ? [rigid.matchedUnguarded, rigid.matchedUnguardedLong] :
                                            [data, data.longHorizon];
    return available.filter(run => run?.flights);
  }
  const isRigid = () => plant !== 'outer';
  const source = () => cases().find(run => run.horizon === horizon) || cases()[0];
  function setHorizons() {
    const available = cases();
    if (!available.some(run => run.horizon === horizon))
      horizon = available[0].horizon;
    horizons.replaceChildren();
    for (const run of available)
      horizons.add(new Option(run.horizon + ' steps', String(run.horizon)));
    horizons.value = String(horizon);
  }
  const flight = () => source().flights[active];
  const timeStep = () => source().dt || data.dt;
  const finalStep = () => Math.max(0, (flight()?.positions?.length || 1) - 1);
  const currentIndex = () => Math.min(Math.floor(step), finalStep());
  const transitions = k => Math.min(k, Math.max(0, (flight()?.status?.length || 1) - 1));
  const wall = p => Math.min(...bound.flatMap(([lo, hi], a) => [p[a] - lo, hi - p[a]]));
  const reference = f => f?.goals?.length ? f.goals : source().goals || data.goals || [];

  ids.forEach(id => modes.add(new Option(methodName(id), id)));
  if (rigid?.flights)
    plants.add(new Option('Rigid · reserve on', 'guarded'));
  if (rigid?.matchedUnguarded?.flights)
    plants.add(new Option('Rigid · reserve off', 'unguarded'));
  plants.value = plant;
  function setController() {
    const available = Object.keys(source().flights);
    for (const opt of modes.options)
      opt.disabled = !available.includes(opt.value);
    if (!available.includes(active))
      active = available.includes('contraction') ? 'contraction' : available[0];
    modes.value = active;
  }

  function cell(row, value, tag = 'td') {
    const c = document.createElement(tag);
    c.textContent = value;
    row.append(c);
    return c;
  }
  function head(id, values) {
    const h = byId(id);
    h.replaceChildren();
    const r = document.createElement('tr');
    values.forEach(s => cell(r, s, 'th'));
    h.append(r);
  }

  function benchmark() {
    const b = source().benchmark;
    const list = b?.metrics || {};
    const body = byId('table-body');
    body.replaceChildren();
    const panel = byId('comparison').closest('section');
    panel.hidden = !Object.keys(list).length;
    if (!panel.hidden) {
      byId('comparison').textContent =
          isRigid() ? 'Rigid-body flight trials' : 'Paired flight trials';
      byId('bench-context').textContent = [
        b.episodes ? b.episodes + ' matched seeds' : '',
        (source().horizon || data.horizon) ? 'horizon ' + (source().horizon || data.horizon) : ''
      ].filter(Boolean).join('  ·  ');
      head('table-head', [
        'Controller', isRigid() ? 'Fresh model plans' : 'Fresh certificates', 'RL action passed',
        'Backup steps', isRigid() ? 'Geofence breaches' : 'Flights with violation', 'Mean ‖Δu‖₂',
        'Tracking RMSE'
      ]);
      for (const id of ids) {
        const m = list[id];
        if (!m)
          continue;
        const r = document.createElement('tr');
        r.dataset.active = String(active === id);
        const calls = m.calls ?? m.totalCalls;
        cell(r, methodName(id));
        cell(
            r,
            Number.isFinite(m.freshRate) ? percent(m.freshRate) :
                                           (Number.isFinite(calls) && calls > 0 && id !== 'rl' ?
                                                percent(m.freshCount / calls) :
                                                '—'));
        cell(r, percent(m.admissionRate));
        cell(r, id === 'rl' ? '—' : (m.fallbackCount ?? '—'));
        const violations =
            isRigid() ? source().physics?.[id]?.outsideGeofenceEpisodes : m.violationEpisodes;
        cell(r, Number.isFinite(violations) ? violations + ' / ' + b.episodes : '—');
        cell(r, format(m.meanIntervention) + ' m/s²');
        cell(r, format(m.rmsTrackingError) + ' m');
        body.append(r);
      }
      const comparison = list.contraction && list.open && list.euclidean && list.exact;
      if (isRigid()) {
        const ph = source().physics?.contraction;
        const hover = comparison && !list.euclidean.freshCount && !list.open.freshCount;
        const margin = ph?.closestWallM;
        const wallResult = margin >= 0 ?
            'The smallest geofence margin was ' + format(margin) + ' m.' :
            'The deepest geofence crossing was ' + format(-margin) + ' m.';
        byId('summary').textContent =
            'The contraction filter tracks the requested waypoints with ' +
            format(list.contraction.rmsTrackingError) + ' m RMSE. ' +
            (hover ? 'Both Lipschitz filters execute their initial hover backup. ' : '') +
            'Across ' + b.episodes + ' rigid-body flights, ' +
            (ph?.outsideGeofenceEpisodes ?? '—') + ' cross the geofence with contraction. ' +
            wallResult;
      } else if (comparison && list.open.freshCount === 0 && list.euclidean.freshCount === 0) {
        byId('summary').textContent = 'At ' + horizon +
            ' steps, the contraction filter tracks the waypoints with ' +
            format(list.contraction.rmsTrackingError) +
            ' m RMSE. Both Lipschitz filters execute the pre-certified hover backup. Exact-support tube MPC tracks with ' +
            format(list.exact.rmsTrackingError) + ' m RMSE.';
      } else {
        byId('summary').textContent =
            'Every controller receives the same policy, reference sequence and paired disturbance seeds. At this horizon, the fresh-plan rates and intervention magnitudes show how frequently each filter admits a new plan and how much it changes the requested action.';
      }
      const firstSeed = source().seed ?? source().seedStart ?? (isRigid() ? rigid.seed : data.seed);
      byId('footnote').textContent = 'Replay seed ' + firstSeed +
          '. A passed action is executed unchanged within the numerical tolerance. Intervention is the acceleration correction. ' +
          (isRigid() ?
               '' :
               'A violation includes any checked position, speed or command limit at a sampled step. ') +
          (isRigid() ?
               'Geofence breaches count episodes where the vehicle center crossed a position limit at any physics substep (10 ms).' :
               'Tracking RMSE uses distance from the requested position.');
    }
    const sweep = data.sweep || [];
    byId('sweep-panel').hidden = !sweep.length || plant !== 'outer';
    if (!byId('sweep-panel').hidden) {
      const shown =
          ids.filter(id => id !== 'rl' && sweep.some(s => Number.isFinite(s.counts?.[id])));
      head('sweep-head', ['Prediction horizon', ...shown.map(methodName)]);
      const body2 = byId('sweep-body');
      body2.replaceChildren();
      for (const s of sweep) {
        const r = document.createElement('tr');
        cell(r, s.horizon + ' steps');
        for (const id of shown) {
          const n = s.counts?.[id], den = s.total,
                c = cell(r, Number.isFinite(n) && den ? n + ' / ' + den : '—');
          if (Number.isFinite(n) && den) {
            c.className = 'sweep-cell';
            c.style.setProperty('--frac', percent(n / den));
          }
        }
        body2.append(r);
      }
      byId('sweep-explainer').textContent =
          'A separate test queries the same initial states for all methods. Each cell gives the number of states admitting a fresh backup plan. The exact-support comparator provides a model-specific reference.';
    }
  }

  function fit(c, context) {
    const w = Math.max(1, c.clientWidth), h = Math.max(1, c.clientHeight);
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) {
      c.width = Math.round(w * dpr);
      c.height = Math.round(h * dpr);
    }
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    return [w, h];
  }
  const corners = [];
  for (let z = 0; z < 2; z++)
    for (let y = 0; y < 2; y++)
      for (let x = 0; x < 2; x++)
        corners.push([bound[0][x], bound[1][y], bound[2][z]]);
  function projector(w, h, position, plan, radiusScale) {
    const c = Math.cos(camera.yaw), s = Math.sin(camera.yaw), cp = Math.cos(camera.pitch),
          sp = Math.sin(camera.pitch);
    const view = point => {
      const [x, y, z] = subtract(point, middle);
      return [c * x + s * y, -s * sp * x + c * sp * y + cp * z, s * cp * x - c * cp * y + sp * z];
    };
    const closeup = detail && plan;
    const points = closeup ? [...plan.centers, position] : corners;
    const projected = points.map(view);
    // Orthographic support balls project to disks. Fit their displayed rims in the close-up.
    const radii = closeup ? [...plan.radii.map(r => r * radiusScale), 0] : points.map(() => 0);
    const ext = a => [
      Math.min(...projected.map((p, i) => p[a] - radii[i])),
      Math.max(...projected.map((p, i) => p[a] + radii[i]))
    ];
    const [x0, x1] = ext(0), [y0, y1] = ext(1);
    const padX = closeup ? 36 : (w < 500 ? 14 : 32);
    const padTop = closeup ? 78 : 48, padBottom = w < 500 ? 44 : 39;
    const scale =
        Math.max(3, Math.min((w - 2 * padX) / Math.max(1.3, x1 - x0),
                            (h - padTop - padBottom) / Math.max(1.3, y1 - y0))) *
        camera.zoom;
    const centerX = w / 2 - (x0 + x1) * scale / 2,
          centerY = (h + padTop - padBottom) / 2 + (y0 + y1) * scale / 2;
    const project = point => {
      const [x, y, d] = view(point);
      return [centerX + x * scale, centerY - y * scale, d]
    };
    return {project, scale};
  }
  function path(points, closed = false) {
    if (!points.length)
      return;
    ctx.beginPath();
    ctx.moveTo(points[0][0], points[0][1]);
    for (let i = 1; i < points.length; i++)
      ctx.lineTo(points[i][0], points[i][1]);
    if (closed)
      ctx.closePath();
  }
  function stroke(points, col, width = 1, closed = false) {
    if (points.length < 2)
      return;
    path(points, closed);
    ctx.strokeStyle = col;
    ctx.lineWidth = width;
    ctx.stroke();
  }
  function fill(points, col) {
    if (points.length < 3)
      return;
    path(points, true);
    ctx.fillStyle = col;
    ctx.fill();
  }
  function marker(p, r, col) {
    ctx.beginPath();
    ctx.arc(p[0], p[1], r, 0, Math.PI * 2);
    ctx.fillStyle = col;
    ctx.fill();
  }
  function disk(p, rx, ry, col, outline) {
    ctx.beginPath();
    ctx.ellipse(p[0], p[1], Math.max(.1, rx), Math.max(.1, ry), 0, 0, Math.PI * 2);
    if (col) {
      ctx.fillStyle = col;
      ctx.fill();
    }
    if (outline) {
      ctx.strokeStyle = outline;
      ctx.lineWidth = 1;
      ctx.stroke();
    }
  }

  function volume(project, location) {
    const p = corners.map(project);
    // Context outside the flight box helps distinguish a wall crossing from the edge of the map.
    const zFloor = bound[2][0];
    const [west, east] = [Math.floor(bound[0][0] - 2), Math.ceil(bound[0][1] + 2)];
    const [south, north] = [Math.floor(bound[1][0] - 2), Math.ceil(bound[1][1] + 2)];
    const ground = (x, y) => project([x, y, zFloor]);
    fill([ground(west, south), ground(east, south), ground(east, north), ground(west, north)],
         'rgba(51,82,88,.34)');
    for (let x = west; x <= east; x++)
      stroke([ground(x, south), ground(x, north)], 'rgba(128,170,176,.18)', .7);
    for (let y = south; y <= north; y++)
      stroke([ground(west, y), ground(east, y)], 'rgba(128,170,176,.18)', .7);
    fill([p[0], p[1], p[3], p[2]], 'rgba(31,65,68,.73)');
    const faces = [[0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]];
    faces.map(f => ({f, depth: f.reduce((v, k) => v + p[k][2], 0) / 4}))
        .sort((a, b) => a.depth - b.depth)
        .slice(0, 2)
        .forEach(({f}) => {
          fill(f.map(i => p[i]), 'rgba(68,124,132,.075)');
        });
    if (location) {
      // Tint only a nearby active geofence face. The constraint applies to the vehicle center.
      const facesByAxis = [
        [[0, 2, 6, 4], [1, 3, 7, 5]], [[0, 1, 5, 4], [2, 3, 7, 6]], [[0, 1, 3, 2], [4, 5, 7, 6]]
      ];
      let near = .55, selected = null;
      for (let a = 0; a < 3; a++)
        for (let side = 0; side < 2; side++) {
          const d = side === 0 ? location[a] - bound[a][side] : bound[a][side] - location[a];
          if (d < near) {
            near = d;
            selected = facesByAxis[a][side];
          }
        }
      if (selected) {
        const face = selected.map(i => p[i]);
        fill(face, 'rgba(248,162,119,.095)');
        stroke(face, 'rgba(255,178,137,.69)', 1.25, true);
      }
    }
    for (let x = Math.ceil(bound[0][0]); x < bound[0][1]; x++)
      stroke([ground(x, bound[1][0]), ground(x, bound[1][1])], 'rgba(158,207,189,.30)', .8);
    for (let y = Math.ceil(bound[1][0]); y < bound[1][1]; y++)
      stroke([ground(bound[0][0], y), ground(bound[0][1], y)], 'rgba(158,207,189,.30)', .8);
    for (const [a, b] of [
             [0, 1], [1, 3], [3, 2], [2, 0], [0, 4], [1, 5], [2, 6], [3, 7], [4, 5], [5, 7], [7, 6],
             [6, 4]]) {
      const top = a >= 4 && b >= 4;
      if (top)
        ctx.setLineDash([3, 5]);
      stroke([p[a], p[b]], top ? 'rgba(151,200,199,.34)' : 'rgba(151,200,199,.40)', top ? .85 : 1);
      ctx.setLineDash([]);
    }
    for (const q of p)
      marker(q, 1.6, 'rgba(183,225,213,.64)');
    if (!detail) {
      const edge = p.slice(0, 4).reduce((left, pt, i) => pt[0] < p[left][0] ? i : left, 0);
      const floor = corners[edge];
      ctx.font = '10px ui-monospace, monospace';
      ctx.fillStyle = '#b8cecf';
      for (const z of [bound[2][0], middle[2], bound[2][1]]) {
        const [x, y] = project([floor[0], floor[1], z]);
        const direction = x < 43 ? 1 : -1;
        ctx.textAlign = direction > 0 ? 'left' : 'right';
        stroke([[x + direction * 4, y], [x, y]], '#85a5a9', 1);
        ctx.fillText(z + ' m', x + direction * 7, y + 3);
      }
    }
  }
  function waypoints(project, goals, k) {
    if (!goals.length)
      return;
    const unique =
        goals.filter((p, i) => finitePoint(p) && (!i || length(subtract(p, goals[i - 1])) > .0001));
    if (unique.length > 0 && unique.length < 20) {
      ctx.setLineDash([4, 5]);
      stroke(unique.map(project), 'rgba(255,202,121,.43)', 1);
      ctx.setLineDash([]);
      for (const g of unique) {
        const [x, y] = project(g);
        stroke([[x - 3, y], [x, y - 3], [x + 3, y], [x, y + 3]], 'rgba(255,208,136,.62)', 1, true);
      }
    } else if (unique.length > 0) {
      ctx.setLineDash([4, 5]);
      stroke(unique.map(project), 'rgba(255,202,121,.70)', 1.5);
      ctx.setLineDash([]);
    }
    const g = goals[Math.min(k, goals.length - 1)];
    if (!finitePoint(g))
      return;
    const [x, y] = project(g);
    stroke([[x - 6, y], [x, y - 6], [x + 6, y], [x, y + 6]], colors.reference, 1.6, true);
  }
  function previousPlan(f, k) {
    const plan = f?.plans?.[k];
    return plan && plan.centers?.length && plan.centers.every(finitePoint) ? plan : null;
  }
  function prediction(project, scale, plan, radiusScale) {
    if (!plan)
      return;
    const pts = plan.centers.map(project);
    const rr = plan.radii || [];
    if (rr.length === pts.length) {
      // The support balls are projected orthographically. Draw sample-time balls and their
      // interpolated silhouette.
      const left = [], right = [];
      for (let i = 0; i < pts.length; i++) {
        const p = pts[i], prev = pts[Math.max(0, i - 1)],
              next = pts[Math.min(pts.length - 1, i + 1)];
        const dx = next[0] - prev[0], dy = next[1] - prev[1], mag = Math.hypot(dx, dy),
              r = Math.max(0, rr[i]) * radiusScale * scale;
        if (!Number.isFinite(r))
          continue;
        const nx = mag > 1e-6 ? -dy / mag : 0, ny = mag > 1e-6 ? dx / mag : 1;
        left.push([p[0] + nx * r, p[1] + ny * r]);
        right.push([p[0] - nx * r, p[1] - ny * r]);
      }
      fill([...left, ...right.slice().reverse()], 'rgba(83,193,231,.24)');
      stroke(left, 'rgba(151,230,252,.72)', 1.15);
      stroke(right, 'rgba(151,230,252,.72)', 1.15);
      if (detail && Number.isFinite(rr[rr.length - 1])) {
        ctx.font = '11px ui-monospace, monospace';
        ctx.textAlign = 'left';
        ctx.fillStyle = colors.prediction;
        ctx.fillText('Model radius ' + format(rr[rr.length - 1], 3) + ' m at horizon end', 16, 62);
      }
      const stride = Math.max(1, Math.ceil(pts.length / 11));
      for (let i = 1; i < pts.length; i++)
        if (i % stride === 0 || i === pts.length - 1) {
          const radius = rr[i] * radiusScale;
          if (radius * scale <= .3)
            continue;
          const center = plan.centers[i];
          const tangent = subtract(plan.centers[Math.min(i + 1, pts.length - 1)], plan.centers[i - 1]);
          if (length(tangent) > 1e-6) {
            // Cross sections perpendicular to the nominal path give depth as the camera rotates.
            const forward = unit(tangent);
            const u = unit(cross(forward, Math.abs(forward[2]) < .85 ? [0, 0, 1] : [1, 0, 0]));
            const v = cross(forward, u);
            const ring = Array.from({length: 30}, (_, j) => {
              const angle = j * 2 * Math.PI / 30;
              return project(center.map((c, axis) =>
                  c + radius * (Math.cos(angle) * u[axis] + Math.sin(angle) * v[axis])));
            });
            stroke(ring, 'rgba(164,231,250,.68)', .95, true);
          }
          disk(pts[i], radius * scale, radius * scale, 'rgba(106,203,232,.028)',
               i === pts.length - 1 ? 'rgba(174,233,252,.66)' : 'rgba(153,218,241,.16)');
        }
    }
    ctx.setLineDash([3, 4]);
    stroke(pts, colors.prediction, 1.6);
    ctx.setLineDash([]);
  }

  function quaternionAxes(q) {
    const [w, x, y, z] = q;
    return [
      [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)],
      [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)],
      [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)]
    ];
  }
  function drone(project, scale, pos, action, q, age, violated, w) {
    // Outer-loop attitude is illustrative. Rigid-body replays use the logged body-to-world
    // quaternion.
    let basis;
    if (q && q.length === 4 && q.every(Number.isFinite))
      basis = quaternionAxes(q);
    else {
      const u = action?.length === 3 ? action : [0, 0, 0], up = unit([u[0], u[1], 9.81 + u[2]]);
      const lateral = unit(cross(up, [1, 0, 0]));
      basis = [unit(cross(lateral, up)), lateral, up];
    }
    const arm = clamp(w * .035, 13, 23) / scale;
    const local = (x, y, z) => add(
        pos, times([0, 1, 2].map(i => basis[0][i] * x + basis[1][i] * y + basis[2][i] * z), arm));
    const at = (x, y, z) => project(local(x, y, z));
    const anchor = project(pos), base = project([pos[0], pos[1], bound[2][0]]);
    disk(base, Math.max(5, arm * scale * .78), Math.max(2, arm * scale * .24), 'rgba(3,15,21,.45)');
    ctx.setLineDash([2, 4]);
    stroke([anchor, base], 'rgba(168,231,205,.46)', .8);
    ctx.setLineDash([]);
    const arms = [[-.78, -.78], [.78, -.78], [.78, .78], [-.78, .78]]
                     .map(([x, y], i) => ({x, y, i, p: at(x, y, .05)}))
                     .sort((a, b) => a.p[2] - b.p[2]);
    for (const y of [-.30, .30]) {
      const skid = at(-.34, y, -.29), toe = at(.40, y, -.29);
      stroke(
          [at(-.23, y, -.08), skid, toe, at(.35, y, -.12)], '#829a9e',
          Math.max(1.2, arm * scale * .055));
    }
    for (const {x, y, p} of arms) {
      const inside = at(x * .13, y * .13, -.035);
      stroke([inside, p], '#0a161e', Math.max(3, arm * scale * .25));
      stroke([inside, p], '#a1b6b6', Math.max(1.5, arm * scale * .105));
    }
    const body =
        [[-.44, -.22], [.36, -.24], [.53, -.14], [.52, .13], [.34, .25], [-.44, .22], [-.52, 0]];
    const bottom = body.map(([x, y]) => at(x, y, -.19)),
          upper = body.map(([x, y]) => at(x, y, .20));
    const sides =
        body.map((_, i) => {
              const j = (i + 1) % body.length;
              return [bottom[i], bottom[j], upper[j], upper[i]];
            })
            .sort((a, b) => a.reduce((s, p) => s + p[2], 0) - b.reduce((s, p) => s + p[2], 0));
    for (const face of sides) {
      fill(face, '#536b75');
      stroke(face, '#253c48', .75, true);
    }
    fill(upper, '#e4efe9');
    stroke(upper, '#eaf7ef', .8, true);
    fill(
        [[.29, -.18], [.48, -.10], [.48, .11], [.29, .19], [.18, .08], [.18, -.08]].map(
            ([x, y]) => at(x, y, .21)),
        '#385565');
    const accent = violated ? colors.breach : colors.path;
    for (const {x, y, i, p} of arms) {
      const rc = Array.from(
          {length: 25},
          (_, j) =>
              at(x + .45 * Math.cos(j * Math.PI / 12), y + .45 * Math.sin(j * Math.PI / 12), .10));
      fill(rc, 'rgba(200,231,225,.16)');
      stroke(rc, 'rgba(213,250,230,.78)', .85, true);
      const t = (age * .95 + i * 1.1) * (i % 2 === 0 ? 1 : -1), vx = .42 * Math.cos(t),
            vy = .42 * Math.sin(t);
      stroke([at(x - vx, y - vy, .105), at(x + vx, y + vy, .105)], 'rgba(237,251,236,.78)', 1.35);
      stroke([at(x, y, -.085), at(x, y, .12)], '#758f94', Math.max(3, arm * scale * .16));
      marker(p, Math.max(1.35, arm * scale * .055), '#324b54');
      marker(at(x, y, .145), 1.15, i < 2 ? accent : '#f5cc92');
    }
  }

  function attitude(f, k, t) {
    const qs = f?.quaternions;
    if (!qs?.[k])
      return null;
    const a = qs[k], b = qs[Math.min(k + 1, qs.length - 1)];
    if (!b)
      return a;
    const blended = lerp(a, dot(a, b) < 0 ? times(b, -1) : b, t);
    return unit(blended);
  }
  function axisWidget(project, w, h) {
    if (w < 350)
      return;
    const a = project(middle), o = [w - 39, h - 51], len = 13;
    const axes = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    ctx.font = '9px ui-monospace, monospace';
    ctx.textAlign = 'center';
    for (let i = 0; i < 3; i++) {
      const b = project(add(middle, axes[i])), d = [b[0] - a[0], b[1] - a[1]], n = Math.hypot(...d);
      if (!n)
        continue;
      const end = [o[0] + len * d[0] / n, o[1] + len * d[1] / n];
      stroke([o, end], '#9bb6bd', 1);
      ctx.fillStyle = '#c2d6d9';
      ctx.fillText('xyz'[i], end[0] + 5 * d[0] / n, end[1] + 5 * d[1] / n);
    }
  }
  function drawScene(f, k, t) {
    const [w, h] = fit(canvas, ctx);
    const plan = k < finalStep() ? previousPlan(f, transitions(k)) : null;
    const radiusScale = Number(tubeScale.value);
    const visiblePlan = tubeToggle.checked ? plan : null;
    if (detail && !visiblePlan) {
      detail = false;
      camera.zoom = 1;
      byId('focus').setAttribute('aria-pressed', 'false');
    }
    const {project, scale} = projector(w, h, f?.positions?.[k], visiblePlan, radiusScale);
    ctx.clearRect(0, 0, w, h);
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    volume(project, f?.positions?.[k]);
    waypoints(project, reference(f), k);
    const other = source().flights.rl;
    const ghostKey = byId('ghost-key');
    ghostKey.hidden = active === 'rl' || !other?.positions?.length;
    if (!ghostKey.hidden && byId('ghost-toggle').checked) {
      const ghost = other.positions.map(project);
      ctx.setLineDash([3, 4]);
      stroke(ghost, 'rgba(248,150,130,.74)', 1.25);
      ctx.setLineDash([]);
      const q = ghost[Math.min(k, ghost.length - 1)];
      disk(q, 4.5, 4.5, '#284048', colors.breach);
    }
    const pos = f?.positions;
    byId('empty').hidden = !!pos?.length;
    byId('plan-key').hidden = active === 'rl';
    tubeScale.disabled = !visiblePlan;
    byId('focus').disabled = !visiblePlan;
    byId('focus').textContent = detail ? 'Full room' : 'Inspect tube';
    if (pos?.length) {
      const trajectory = pos.map(project);
      stroke(trajectory, 'rgba(129,210,172,.27)', 1.45);
      const near = lerp(pos[k], pos[Math.min(k + 1, pos.length - 1)], t);
      if (visiblePlan)
        prediction(project, scale, plan, radiusScale);
      const stops = trajectory.slice(0, k + 1);
      stops.push(project(near));
      stroke(stops, 'rgba(86,224,159,.15)', 6.0);
      stroke(stops, colors.path, 2.25);
      const violations = f.violated || [];
      for (let i = 1; i <= k; i++)
        if (violations[i] || violations[i - 1])
          stroke([trajectory[i - 1], trajectory[i]], colors.breach, 2.5);
      marker(trajectory[0], 3.5, '#173c39');
      disk(trajectory[0], 3.7, 3.7, null, colors.path);
      drone(
          project, scale, near, f.actions?.[transitions(k)], attitude(f, k, t), step, violations[k],
          w);
    }
    axisWidget(project, w, h);
  }

  function profile(f, k) {
    const [w, h] = fit(chart, plot);
    plot.clearRect(0, 0, w, h);
    const pos = f?.positions || [], goals = reference(f);
    if (!pos.length)
      return;
    const lo = Math.min(bound[2][0], ...goals.map(v => v[2]), ...pos.map(v => v[2])),
          hi = Math.max(bound[2][1], ...goals.map(v => v[2]), ...pos.map(v => v[2]));
    const pt = (i, z, n) =>
        [2 + (w - 4) * i / Math.max(1, n - 1),
         h - 3 - (h - 9) * (z - lo) / Math.max(1e-6, hi - lo)];
    for (let i = 0; i < 3; i++) {
      const y = 3 + i * (h - 7) / 2;
      plot.beginPath();
      plot.moveTo(0, y);
      plot.lineTo(w, y);
      plot.strokeStyle = '#dfe7df';
      plot.lineWidth = .8;
      plot.stroke();
    }
    function line(arr, col, dashed) {
      if (!arr.length)
        return;
      plot.beginPath();
      arr.forEach((v, i) => {
        const p = pt(i, v[2], arr.length);
        i ? plot.lineTo(...p) : plot.moveTo(...p);
      });
      plot.strokeStyle = col;
      plot.setLineDash(dashed ? [3, 3] : []);
      plot.lineWidth = dashed ? 1.3 : 1.8;
      plot.stroke();
      plot.setLineDash([]);
    }
    line(goals, '#ad7a36', true);
    line(pos, '#238864', false);
    const p = pt(k, pos[k][2], pos.length);
    plot.strokeStyle = '#61776a';
    plot.beginPath();
    plot.moveTo(p[0], 0);
    plot.lineTo(p[0], h);
    plot.lineWidth = .8;
    plot.stroke();
    plot.fillStyle = '#087a56';
    plot.beginPath();
    plot.arc(p[0], p[1], 2.8, 0, Math.PI * 2);
    plot.fill();
  }
  const statuses = {
    fresh: 'Fresh plan',
    backup: 'Stored backup',
    terminal: 'Certified hover',
    unfiltered: 'Unfiltered',
    unavailable: 'Unavailable'
  };
  function readout(f, k) {
    const p = f?.positions?.[k], a = transitions(k),
          st = f?.status?.[a] || (active === 'rl' ? 'unfiltered' : 'unavailable');
    const action = f?.actions?.[a], req = f?.requests?.[a], status = byId('status');
    const end = k === finalStep() && finalStep() > 0;
    const rigidStatus = {
      fresh: 'Fresh model plan',
      backup: 'Stored model plan',
      terminal: 'Hover backup',
      unfiltered: 'Unfiltered'
    };
    byId('status-label').textContent = isRigid() ? 'Predictor' : 'Certificate';
    status.textContent = p ?
        (end ? 'End of replay' : ((isRigid() ? rigidStatus : statuses)[st] || st)) :
        'Unavailable';
    status.dataset.tone = st === 'fresh' ? 'ok' : st === 'unfiltered' || end ? '' : 'warn';
    byId('alt').textContent = p ? format(p[2]) + ' m' : '—';
    byId('clearance').textContent = p ? format(wall(p)) + ' m' : '—';
    byId('correction').textContent = !end && finitePoint(action) && finitePoint(req) ?
        format(length(subtract(action, req))) + ' m/s²' :
        '—';
    byId('clock').textContent =
        format(k * timeStep(), 1) + ' / ' + format(finalStep() * timeStep(), 1) + ' s';
  }
  function stateChanged(reset = false) {
    const lastStep = finalStep();
    step = reset ? Math.min(Math.round(lastStep * .325), lastStep) : clamp(step, 0, lastStep);
    scrub.max = String(lastStep);
    scrub.value = String(Math.floor(step));
    scrub.disabled = !lastStep;
    byId('play').disabled = !lastStep;
    byId('method-copy').textContent =
        'At each step the filter searches for a constrained backup plan with a first action close to the policy request. Ancillary feedback and a contraction metric bound the tracking error along the plan. Blue rings show the predicted position bounds around the nominal path. Select 1× for their physical radius, or Inspect tube to read the final model radius in metres.';
    const reserve = plant === 'guarded';
    byId('model-note').textContent = isRigid() ?
        (reserve ? 'Empirical rigid-body replay · common lag reserve on.' :
                   'Empirical rigid-body replay · common lag reserve off.') :
        'Translational predictor · certificate evaluated under its disturbance bound.';
    const reserves = rigid?.reserves;
    const reserveDetails = reserve && reserves ?
        ' Every filter uses the same extra margins for actuator lag (' + format(reserves[0], 3) +
            ' m, ' + format(reserves[1], 3) + ' m/s and ' + format(reserves[2], 2) + ' m/s²).' :
        ' The four planners use their original constraint limits without a lag reserve.';
    byId('scope-copy').textContent = isRigid() ?
        'Four lagged rotor thrusts drive a nonlinear rigid body with simulated attitude. Geofence checks use the vehicle center every 10 ms. The translational certificate applies to the predictor. Safety on this plant is measured empirically.' +
            reserveDetails :
        'The translational simulation controls acceleration independently along three axes. The drone icon is enlarged for visibility, with illustrative attitude. The paper evaluates an inverted pendulum. This flight is a companion experiment.';
    benchmark();
    lastDrawn = '';
    requestDraw();
  }
  function requestDraw() {
    dirty = true;
    if (!frame)
      frame = requestAnimationFrame(render);
  }
  function render(now) {
    frame = 0;
    if (playing && last !== null) {
      step = Math.min(finalStep(), step + Math.min(.15, (now - last) / 1000) / timeStep());
      if (step >= finalStep())
        setPlaying(false);
    }
    last = playing ? now : null;
    if (dirty || playing) {
      dirty = false;
      const k = currentIndex(), f = flight();
      drawScene(f, k, step - k);
      const key = plant + active + horizon + k;
      if (key !== lastDrawn) {
        lastDrawn = key;
        scrub.value = String(k);
        profile(f, k);
        readout(f, k);
      }
    }
    if (playing && !frame)
      frame = requestAnimationFrame(render);
  }
  function setPlaying(on) {
    playing = on;
    last = null;
    byId('play').setAttribute('aria-label', on ? 'Pause flight' : 'Play flight');
    byId('play').title = on ? 'Pause' : 'Play';
    byId('play-path').setAttribute('d', on ? 'M4 3h4v14H4zm8 0h4v14h-4z' : 'M5 2.7 17 10 5 17.3Z');
    requestDraw();
  }
  byId('play').addEventListener('click', () => {
    if (!playing && step >= finalStep())
      step = 0;
    setPlaying(!playing);
  });
  scrub.addEventListener('input', () => {
    setPlaying(false);
    step = Number(scrub.value);
    requestDraw();
  });
  modes.addEventListener('change', () => {
    active = modes.value;
    setPlaying(false);
    stateChanged();
  });
  plants.addEventListener('change', () => {
    plant = plants.value;
    setPlaying(false);
    setHorizons();
    setController();
    stateChanged();
  });
  horizons.addEventListener('change', () => {
    horizon = Number(horizons.value);
    setPlaying(false);
    setController();
    stateChanged();
  });
  tubeToggle.addEventListener('change', requestDraw);
  tubeScale.addEventListener('change', requestDraw);
  byId('ghost-toggle').addEventListener('change', requestDraw);
  const zoomBy = f => {
    camera.zoom = clamp(camera.zoom * f, .6, 3.1);
    requestDraw();
  };
  byId('zoom-in').addEventListener('click', () => zoomBy(1.18));
  byId('zoom-out').addEventListener('click', () => zoomBy(1 / 1.18));
  byId('focus').addEventListener('click', () => {
    detail = !detail;
    camera.zoom = 1;
    byId('focus').setAttribute('aria-pressed', String(detail));
    requestDraw();
  });
  byId('reset-camera').addEventListener('click', () => {
    camera = {...homeCamera};
    detail = false;
    byId('focus').setAttribute('aria-pressed', 'false');
    requestDraw();
  });
  canvas.addEventListener('pointerdown', e => {
    if (e.button !== 0)
      return;
    canvas.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, [e.clientX, e.clientY]);
    if (pointers.size === 2) {
      const [p, q] = pointers.values();
      pinchDistance = length(subtract(p, q));
    }
  });
  canvas.addEventListener('pointermove', e => {
    const prev = pointers.get(e.pointerId);
    if (!prev)
      return;
    const next = [e.clientX, e.clientY];
    pointers.set(e.pointerId, next);
    if (pointers.size === 2) {
      const [p, q] = pointers.values(), dist = length(subtract(p, q));
      if (pinchDistance > 0)
        zoomBy(dist / pinchDistance);
      pinchDistance = dist;
    } else {
      camera.yaw -= (next[0] - prev[0]) * .008;
      camera.pitch = clamp(camera.pitch + (next[1] - prev[1]) * .006, -.75, 1.3);
      requestDraw();
    }
  });
  for (const type of ['pointerup', 'pointercancel', 'lostpointercapture'])
    canvas.addEventListener(type, e => {
      pointers.delete(e.pointerId);
      pinchDistance = 0;
    });
  canvas.addEventListener('wheel', e => {
    e.preventDefault();
    zoomBy(Math.exp(-clamp(e.deltaY, -80, 80) * .003));
  }, {passive: false});
  canvas.addEventListener('keydown', e => {
    if (!['ArrowRight', 'ArrowLeft', 'ArrowUp', 'ArrowDown', '+', '-'].includes(e.key))
      return;
    e.preventDefault();
    if (e.key === 'ArrowRight')
      camera.yaw -= .14;
    else if (e.key === 'ArrowLeft')
      camera.yaw += .14;
    else if (e.key === 'ArrowUp')
      camera.pitch = clamp(camera.pitch + .10, -.75, 1.3);
    else if (e.key === 'ArrowDown')
      camera.pitch = clamp(camera.pitch - .10, -.75, 1.3);
    else
      zoomBy(e.key === '+' ? 1.14 : 1 / 1.14);
    requestDraw();
  });
  document.addEventListener('visibilitychange', () => {
    if (document.hidden)
      setPlaying(false);
  });
  window.addEventListener('resize', () => {
    lastDrawn = '';
    requestDraw();
  });
  setHorizons();
  setController();
  stateChanged(true);
})();
