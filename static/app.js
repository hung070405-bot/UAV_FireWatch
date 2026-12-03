const $ = id => document.getElementById(id);
let uploaded = '';
let busy = false;
let isRunning = false;
let lastEvent = null;
let lastFetchedEventId = null;
let dismissedEventId = null;
let eventSignature = '';
let audioContext;

function setText(id, value) {
  const el = $(id);
  if (el) el.textContent = value;
}

const labels = {
  IDLE: 'Chưa bắt đầu',
  CONNECTING: 'Đang kết nối',
  MONITORING: 'Đang giám sát',
  SUSPECT: 'Có dấu hiệu',
  ALERT: 'Cần kiểm tra',
  STOPPED: 'Đã dừng',
  ENDED: 'Hết video',
  ERROR: 'Lỗi nguồn / xử lý'
};

const reviews = {
  new: 'Chưa xác nhận',
  confirmed: 'Đã xác nhận',
  false_alarm: 'Báo nhầm'
};

const riskConfig = {
  LOW: { cls: 'risk-low', label: 'Cấp 1 · An toàn' },
  MEDIUM: { cls: 'risk-medium', label: 'Cấp 2 · Nghi vấn' },
  HIGH: { cls: 'risk-high', label: 'Cấp 3 · Cháy lan' }
};

const dateFormatter = new Intl.DateTimeFormat('vi-VN', {
  dateStyle: 'short',
  timeStyle: 'medium'
});

const labelNames = {
  fire: 'lửa',
  smoke: 'khói',
  vung_mau_nong: 'vùng màu nóng',
  vung_lua_nhiet: 'vùng lửa nhiệt'
};

function cleanUiText(value) {
  return String(value || '')
    .replace(/\s*\(\s*([^)]+)\s*\)/g, ' · $1')
    .replace(/[()]/g, '')
    .trim();
}

function viLabels(value) {
  return String(value || '')
    .split(',')
    .map(s => labelNames[s.trim()] || cleanUiText(s))
    .join(', ');
}

function error(message = '') {
  const el = $('error');
  if (!el) return;
  el.textContent = cleanUiText(message);
  el.hidden = !message;
}

async function api(path, data) {
  const options = data === undefined ? {} : {
    method: 'POST',
    headers: { 'X-Requested-With': 'FireWatch' }
  };
  if (data instanceof FormData) {
    options.body = data;
  } else if (data !== undefined) {
    options.headers['Content-Type'] = 'application/json';
    options.body = JSON.stringify(data);
  }
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) {
    throw new Error(result.error || 'Không gửi được yêu cầu. Kiểm tra kết nối máy chủ và thử lại.');
  }
  return result;
}

/* Quản lý ngăn trượt Thiết lập & Nhật ký */
let activeDrawer = null;

function openDrawer(drawerEl, triggerBtn) {
  if (!drawerEl) return;
  const isSame = activeDrawer === drawerEl && !drawerEl.hidden;
  closeDrawers();
  if (isSame) return;

  drawerEl.hidden = false;
  if ($('drawerBackdrop')) $('drawerBackdrop').hidden = false;
  if (triggerBtn) triggerBtn.setAttribute('aria-expanded', 'true');
  activeDrawer = drawerEl;
}

function closeDrawers() {
  [$('settingsDrawer'), $('logsDrawer')].forEach(d => {
    if (d) d.hidden = true;
  });
  [$('openSettingsBtn'), $('openLogsBtn')].forEach(b => {
    if (b) b.setAttribute('aria-expanded', 'false');
  });
  if ($('drawerBackdrop')) $('drawerBackdrop').hidden = true;
  activeDrawer = null;
}

if ($('openSettingsBtn')) {
  $('openSettingsBtn').onclick = () => openDrawer($('settingsDrawer'), $('openSettingsBtn'));
}
if ($('openLogsBtn')) {
  $('openLogsBtn').onclick = async () => {
    openDrawer($('logsDrawer'), $('openLogsBtn'));
    try {
      await refreshEvents();
    } catch (_) {}
  };
}
if ($('drawerBackdrop')) {
  $('drawerBackdrop').onclick = closeDrawers;
}
document.querySelectorAll('.drawer-close').forEach(btn => {
  btn.onclick = closeDrawers;
});

/* Điều khiển bản đồ tác chiến Leaflet dạng PiP */
const DEFAULT_HOME = [14.160000, 108.000000];
let tacticalMap = null;
let satelliteLayer = null;
let satelliteEnabled = true;
let followUav = true;
let mapExpanded = false;
let pipCustomPos = false;
let uavMarker = null;
let homeMarker = null;
let fovLayer = null;
let trailLayer = null;
let pinLayerGroup = null;
let targetLayerGroup = null;
let inspectLineLayer = null;
let inspectTargetMarker = null;
let mapPopupOpen = false;
let lastPanLatLng = null;

function clampPipPosition(leftPx, topPx) {
  const card = $('tactical-map-section');
  const stage = $('monitor');
  if (!card || !stage || window.innerWidth <= 960) return null;
  const pad = 12;
  const maxLeft = Math.max(pad, stage.clientWidth - card.offsetWidth - pad);
  const maxTop = Math.max(pad, stage.clientHeight - card.offsetHeight - pad);
  const left = Math.max(pad, Math.min(maxLeft, Math.round(leftPx)));
  const top = Math.max(pad, Math.min(maxTop, Math.round(topPx)));
  card.style.left = left + 'px';
  card.style.top = top + 'px';
  card.style.right = 'auto';
  card.style.bottom = 'auto';
  pipCustomPos = true;
  return { left, top, maxLeft, maxTop };
}

function resetPipPosition() {
  const card = $('tactical-map-section');
  if (!card) return;
  card.style.left = '';
  card.style.top = '';
  card.style.right = '';
  card.style.bottom = '';
  pipCustomPos = false;
  try {
    localStorage.removeItem('firewatch_pip_pos');
  } catch (_) {}
  if (tacticalMap) setTimeout(() => tacticalMap && tacticalMap.invalidateSize(), 60);
}

function initDraggablePipMap() {
  const card = $('tactical-map-section');
  const handle = $('pipDragHandle');
  const stage = $('monitor');
  if (!card || !handle || !stage) return;

  try {
    const saved = JSON.parse(localStorage.getItem('firewatch_pip_pos') || 'null');
    if (saved && typeof saved.rx === 'number' && typeof saved.ry === 'number' && window.innerWidth > 960) {
      const pad = 12;
      const maxLeft = Math.max(pad, stage.clientWidth - card.offsetWidth - pad);
      const maxTop = Math.max(pad, stage.clientHeight - card.offsetHeight - pad);
      clampPipPosition(saved.rx * maxLeft, saved.ry * maxTop);
    }
  } catch (_) {}

  let dragState = null;

  handle.addEventListener('pointerdown', e => {
    if (e.button !== 0 || window.innerWidth <= 960) return;
    if (e.target && e.target.closest('button')) return;
    const stageRect = stage.getBoundingClientRect();
    const cardRect = card.getBoundingClientRect();
    const startLeft = cardRect.left - stageRect.left;
    const startTop = cardRect.top - stageRect.top;
    dragState = {
      pointerId: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      startLeft,
      startTop,
      lastPos: clampPipPosition(startLeft, startTop)
    };
    card.classList.add('is-dragging');
    try {
      handle.setPointerCapture(e.pointerId);
    } catch (_) {}
    e.preventDefault();
  });

  handle.addEventListener('pointermove', e => {
    if (!dragState || e.pointerId !== dragState.pointerId) return;
    const dx = e.clientX - dragState.startX;
    const dy = e.clientY - dragState.startY;
    dragState.lastPos = clampPipPosition(dragState.startLeft + dx, dragState.startTop + dy);
  });

  function finishDrag(e) {
    if (!dragState || e.pointerId !== dragState.pointerId) return;
    card.classList.remove('is-dragging');
    try {
      if (handle.hasPointerCapture && handle.hasPointerCapture(e.pointerId)) {
        handle.releasePointerCapture(e.pointerId);
      }
    } catch (_) {}
    const pos = dragState.lastPos;
    dragState = null;
    if (pos) {
      try {
        const rx = pos.maxLeft > 0 ? pos.left / pos.maxLeft : 1;
        const ry = pos.maxTop > 0 ? pos.top / pos.maxTop : 1;
        localStorage.setItem('firewatch_pip_pos', JSON.stringify({ rx, ry }));
      } catch (_) {}
    }
    if (tacticalMap) tacticalMap.invalidateSize();
  }

  handle.addEventListener('pointerup', finishDrag);
  handle.addEventListener('pointercancel', finishDrag);
  handle.addEventListener('dblclick', e => {
    if (e.target && e.target.closest('button')) return;
    resetPipPosition();
  });
}

function setMapExpanded(expanded) {
  const section = $('tactical-map-section');
  const btn = $('mapExpandToggle');
  mapExpanded = Boolean(expanded);
  if (section) section.classList.toggle('is-expanded', mapExpanded);
  if (btn) {
    btn.setAttribute('aria-expanded', mapExpanded ? 'true' : 'false');
    btn.title = mapExpanded ? 'Thu nhỏ bản đồ' : 'Phóng to bản đồ';
    btn.setAttribute('aria-label', btn.title);
  }
  if (tacticalMap || pipCustomPos) {
    setTimeout(() => {
      if (pipCustomPos && section && window.innerWidth > 960) {
        clampPipPosition(section.offsetLeft, section.offsetTop);
      }
      if (tacticalMap) tacticalMap.invalidateSize();
    }, 240);
  }
}

if ($('mapExpandToggle')) {
  $('mapExpandToggle').onclick = () => setMapExpanded(!mapExpanded);
}

document.addEventListener('keydown', e => {
  if (e.key !== 'Escape') return;
  if (activeDrawer) {
    closeDrawers();
  } else if (mapExpanded) {
    setMapExpanded(false);
  }
});

function buildUavDivIcon(headingDeg) {
  const hdg = Number.isFinite(headingDeg) ? headingDeg : 0;
  return window.L.divIcon({
    className: 'fw-icon-wrap',
    iconSize: [28, 28],
    iconAnchor: [14, 14],
    html: `<div class="fw-uav-arrow" style="transform: rotate(${hdg}deg)">`
      + '<svg viewBox="0 0 28 28" width="26" height="26" fill="none">'
      + '<path d="M14 2L24 24L14 19L4 24Z" fill="#38BDF8" stroke="#EFECE6" stroke-width="1.5" stroke-linejoin="round"/>'
      + '</svg></div>'
  });
}

function buildBeaconIcon(kind, isLive) {
  const typeCls = kind === 'smoke' ? 'is-smoke' : 'is-fire';
  const liveCls = isLive ? 'is-live' : '';
  return window.L.divIcon({
    className: 'fw-icon-wrap',
    iconSize: [18, 18],
    iconAnchor: [9, 9],
    html: `<span class="fw-beacon ${typeCls} ${liveCls}"></span>`
  });
}

function pinPopupHtml(pin, isLive) {
  const title = pin.label === 'smoke' ? 'Điểm nghi khói' : 'Điểm cháy mặt đất';
  const rMeta = riskConfig[pin.risk_level] || riskConfig.MEDIUM;
  const distText = pin.distance_m != null ? `${Number(pin.distance_m).toFixed(1)} m` : 'Không xác định';
  const hitsPart = isLive ? 'Đang quét trực tiếp' : `Số lần ghi nhận: ${pin.hits || 1}`;
  const latNum = Number(pin.lat).toFixed(6);
  const lonNum = Number(pin.lon).toFixed(6);
  return `<div><strong>${title}</strong><br>`
    + `Phân cấp: ${rMeta.label}<br>`
    + `Tọa độ: ${Number(pin.lat).toFixed(5)}, ${Number(pin.lon).toFixed(5)}<br>`
    + `Khoảng cách UAV: ${distText}<br>`
    + `Độ tin cậy: ${Math.round(Number(pin.score || 0) * 100)}% · ${hitsPart}`
    + `<div class="fw-popup-actions"><button type="button" class="fw-popup-inspect" data-lat="${latNum}" data-lon="${lonNum}">Điều UAV tới kiểm tra</button></div></div>`;
}

async function dispatchUavInspect(lat, lon) {
  error();
  try {
    const res = await api('/api/uav/inspect', { lat: Number(lat), lon: Number(lon), alt_m: 15.0 });
    if (tacticalMap) tacticalMap.closePopup();
    if (res && res.mission) {
      setText('fireGeoReadout', `Đã lệnh UAV tới kiểm tra ${Number(res.mission.target_lat).toFixed(5)}, ${Number(res.mission.target_lon).toFixed(5)} · cao ${Number(res.mission.alt_m).toFixed(0)} m`);
    }
  } catch (e) {
    error(e.message);
  }
}

function initTacticalMap() {
  const host = $('tacticalMap');
  if (!host || !window.L) return;

  tacticalMap = window.L.map(host, {
    center: DEFAULT_HOME,
    zoom: 17,
    minZoom: 13,
    maxZoom: 20,
    zoomControl: true
  });

  const TacticalGrid = window.L.GridLayer.extend({
    createTile: function (coords) {
      const tile = document.createElement('canvas');
      const size = this.getTileSize();
      tile.width = size.x;
      tile.height = size.y;
      const ctx = tile.getContext('2d');
      ctx.fillStyle = '#111613';
      ctx.fillRect(0, 0, size.x, size.y);

      ctx.strokeStyle = 'rgba(72, 108, 86, 0.20)';
      ctx.lineWidth = 1;
      for (let g = 32; g < size.x; g += 32) {
        ctx.beginPath();
        ctx.moveTo(g, 0);
        ctx.lineTo(g, size.y);
        ctx.moveTo(0, g);
        ctx.lineTo(size.x, g);
        ctx.stroke();
      }

      ctx.strokeStyle = 'rgba(112, 160, 130, 0.34)';
      ctx.strokeRect(0, 0, size.x, size.y);

      ctx.strokeStyle = 'rgba(84, 145, 106, 0.14)';
      ctx.beginPath();
      ctx.moveTo(0, (coords.y * 43) % 190 + 25);
      ctx.quadraticCurveTo(size.x * 0.5, (coords.x * 37) % 180 + 30, size.x, (coords.x * 61) % 170 + 40);
      ctx.stroke();

      return tile;
    }
  });

  new TacticalGrid({ maxZoom: 20 }).addTo(tacticalMap);

  satelliteLayer = window.L.tileLayer(
    'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
    { maxNativeZoom: 17, maxZoom: 20, attribution: 'Esri World Imagery' }
  );
  satelliteLayer.addTo(tacticalMap);
  satelliteEnabled = true;

  const homeIcon = window.L.divIcon({
    className: 'fw-icon-wrap',
    iconSize: [22, 22],
    iconAnchor: [11, 11],
    html: '<div class="fw-home-badge">H</div>'
  });

  homeMarker = window.L.marker(DEFAULT_HOME, { icon: homeIcon, zIndexOffset: 100 }).addTo(tacticalMap);
  homeMarker.bindPopup(`<div><strong>Căn cứ xuất phát · Helipad H</strong><br>Tọa độ: ${DEFAULT_HOME[0].toFixed(6)}, ${DEFAULT_HOME[1].toFixed(6)}</div>`);

  trailLayer = window.L.polyline([], {
    color: '#38BDF8',
    weight: 2,
    opacity: 0.78,
    dashArray: '6 5'
  }).addTo(tacticalMap);

  fovLayer = window.L.polygon([], {
    color: '#38BDF8',
    weight: 1.2,
    opacity: 0.65,
    fillColor: '#38BDF8',
    fillOpacity: 0.16
  }).addTo(tacticalMap);

  pinLayerGroup = window.L.layerGroup().addTo(tacticalMap);
  targetLayerGroup = window.L.layerGroup().addTo(tacticalMap);

  inspectLineLayer = window.L.polyline([], {
    color: '#F97316',
    weight: 2.2,
    opacity: 0.9,
    dashArray: '5 5'
  }).addTo(tacticalMap);

  tacticalMap.on('popupopen', e => {
    mapPopupOpen = true;
    const root = e && e.popup ? e.popup.getElement() : null;
    if (!root) return;
    const btn = root.querySelector('.fw-popup-inspect');
    if (btn) {
      btn.onclick = () => dispatchUavInspect(btn.dataset.lat, btn.dataset.lon);
    }
  });
  tacticalMap.on('popupclose', () => {
    mapPopupOpen = false;
  });

  tacticalMap.on('dragstart', () => {
    setFollowUav(false);
  });

  setTimeout(() => tacticalMap && tacticalMap.invalidateSize(), 120);
  let resizeTimer = null;
  window.addEventListener('resize', () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      if (pipCustomPos && $('tactical-map-section') && window.innerWidth > 960) {
        clampPipPosition($('tactical-map-section').offsetLeft, $('tactical-map-section').offsetTop);
      }
      if (tacticalMap) tacticalMap.invalidateSize();
    }, 150);
  });
}

function setFollowUav(enabled) {
  followUav = Boolean(enabled);
  const btn = $('mapFollowToggle');
  if (btn) btn.setAttribute('aria-pressed', followUav ? 'true' : 'false');
}

function focusMapPoint(lat, lon, titleText) {
  if (!tacticalMap || lat == null || lon == null) return;
  closeDrawers();
  setFollowUav(false);
  setMapExpanded(true);
  setTimeout(() => {
    if (!tacticalMap) return;
    tacticalMap.invalidateSize();
    tacticalMap.flyTo([lat, lon], 18, { duration: 0.45 });
    window.L.popup()
      .setLatLng([lat, lon])
      .setContent(`<div><strong>${cleanUiText(titleText)}</strong><br>Tọa độ: ${Number(lat).toFixed(5)}, ${Number(lon).toFixed(5)}</div>`)
      .openOn(tacticalMap);
  }, 140);
}

function updateTacticalMap(status, fallbackTel) {
  if (!tacticalMap || !window.L) return;

  const uav = status.uav || (fallbackTel && fallbackTel.connected ? fallbackTel : null);
  const flightPath = Array.isArray(status.flight_path) ? status.flight_path : [];
  const fovPoly = Array.isArray(status.fov_polygon) ? status.fov_polygon : [];
  const pins = Array.isArray(status.fire_pins) ? status.fire_pins : [];
  const targets = Array.isArray(status.geo_targets) ? status.geo_targets : [];

  trailLayer.setLatLngs(flightPath);
  fovLayer.setLatLngs(fovPoly.length >= 3 ? fovPoly : []);

  if (uav && uav.lat != null && uav.lon != null) {
    const pos = [Number(uav.lat), Number(uav.lon)];
    const icon = buildUavDivIcon(Number(uav.heading || 0));
    if (!uavMarker) {
      uavMarker = window.L.marker(pos, { icon, zIndexOffset: 500 }).addTo(tacticalMap);
    } else {
      uavMarker.setLatLng(pos);
      uavMarker.setIcon(icon);
    }
    const modeClean = cleanUiText(uav.mode || 'GUIDED');
    const sourceText = uav.simulated ? 'Quỹ đạo DEMO Tây Nguyên' : 'Tín hiệu MAVLink trực tiếp';
    uavMarker.bindPopup(
      `<div><strong>UAV Tuần Tra</strong><br>${sourceText}<br>Tọa độ: ${pos[0].toFixed(5)}, ${pos[1].toFixed(5)}<br>Độ cao: ${Number(uav.alt_rel || 0).toFixed(1)} m · Hướng: ${Math.round(Number(uav.heading || 0))}° · Chế độ: ${modeClean}</div>`
    );

    if (followUav) {
      if (!lastPanLatLng || tacticalMap.distance(lastPanLatLng, pos) >= 3) {
        tacticalMap.panTo(pos, { animate: true, duration: 0.35 });
        lastPanLatLng = pos;
      }
    }
  } else if (uavMarker) {
    tacticalMap.removeLayer(uavMarker);
    uavMarker = null;
    lastPanLatLng = null;
  }

  const mission = status.inspect_mission;
  const isInspecting = Boolean(mission && mission.active && mission.target_lat != null && mission.target_lon != null);
  if ($('mapResumePatrol')) {
    $('mapResumePatrol').hidden = !isInspecting;
  }
  if (inspectLineLayer) {
    if (isInspecting && uav && uav.lat != null && uav.lon != null) {
      inspectLineLayer.setLatLngs([
        [Number(uav.lat), Number(uav.lon)],
        [Number(mission.target_lat), Number(mission.target_lon)]
      ]);
    } else {
      inspectLineLayer.setLatLngs([]);
    }
  }
  if (isInspecting) {
    const rIcon = window.L.divIcon({
      className: 'fw-icon-wrap',
      iconSize: [28, 28],
      iconAnchor: [14, 14],
      html: '<span class="fw-inspect-reticle"></span>'
    });
    if (!inspectTargetMarker) {
      inspectTargetMarker = window.L.marker([mission.target_lat, mission.target_lon], { icon: rIcon, zIndexOffset: 450 }).addTo(tacticalMap);
    } else {
      inspectTargetMarker.setLatLng([mission.target_lat, mission.target_lon]);
    }
  } else if (inspectTargetMarker) {
    tacticalMap.removeLayer(inspectTargetMarker);
    inspectTargetMarker = null;
  }

  if (!mapPopupOpen) {
    pinLayerGroup.clearLayers();
    pins.forEach(pin => {
      const m = window.L.marker([pin.lat, pin.lon], {
        icon: buildBeaconIcon(pin.label, false),
        zIndexOffset: 250
      });
      m.bindPopup(pinPopupHtml(pin, false));
      pinLayerGroup.addLayer(m);
    });

    targetLayerGroup.clearLayers();
    targets.forEach(t => {
      const m = window.L.marker([t.lat, t.lon], {
        icon: buildBeaconIcon(t.label, true),
        zIndexOffset: 400
      });
      m.bindPopup(pinPopupHtml({ ...t, risk_level: status.risk ? status.risk.code : 'MEDIUM' }, true));
      targetLayerGroup.addLayer(m);
    });
  }

  const leadTarget = targets.find(t => t.label === 'fire') || targets[0] || pins[pins.length - 1];
  if (leadTarget) {
    const labelTxt = leadTarget.label === 'smoke' ? 'Khói' : 'Cháy';
    setText('fireGeoReadout', `${labelTxt}: ${Number(leadTarget.lat).toFixed(5)}, ${Number(leadTarget.lon).toFixed(5)} · cách ${Number(leadTarget.distance_m).toFixed(1)} m`);
  } else {
    setText('fireGeoReadout', 'Chưa có điểm cháy chiếu xuống mặt đất');
  }
}

if ($('mapLayerToggle')) {
  $('mapLayerToggle').onclick = () => {
    if (!tacticalMap || !satelliteLayer) return;
    satelliteEnabled = !satelliteEnabled;
    if (satelliteEnabled) {
      satelliteLayer.addTo(tacticalMap);
      $('mapLayerToggle').textContent = 'Lưới';
      $('mapLayerToggle').setAttribute('aria-pressed', 'true');
    } else {
      tacticalMap.removeLayer(satelliteLayer);
      $('mapLayerToggle').textContent = 'Vệ tinh';
      $('mapLayerToggle').setAttribute('aria-pressed', 'false');
    }
  };
}

if ($('mapFollowToggle')) {
  $('mapFollowToggle').onclick = () => {
    setFollowUav(!followUav);
    if (followUav && uavMarker && tacticalMap) {
      tacticalMap.panTo(uavMarker.getLatLng(), { animate: true, duration: 0.35 });
    }
  };
}

if ($('mapClearPins')) {
  $('mapClearPins').onclick = async () => {
    try {
      await api('/api/map/clear-pins', {});
      if (pinLayerGroup) pinLayerGroup.clearLayers();
      setText('fireGeoReadout', 'Đã xóa ghim cũ · đang tiếp tục quét');
    } catch (e) {
      error(e.message);
    }
  };
}

if ($('mapResumePatrol')) {
  $('mapResumePatrol').onclick = async () => {
    try {
      await api('/api/uav/resume', {});
      setText('fireGeoReadout', 'UAV đang quay lại tuyến tuần tra tự động');
    } catch (e) {
      error(e.message);
    }
  };
}

/* Điều khiển biểu mẫu & âm thanh */
if ($('kind')) {
  $('kind').onchange = () => {
    ['file', 'camera', 'stream'].forEach(k => {
      const grp = $(k + 'Options');
      if (grp) grp.hidden = $('kind').value !== k;
    });
  };
}

if ($('mode')) {
  $('mode').onchange = () => {
    if ($('baselineOptions')) $('baselineOptions').hidden = $('mode').value !== 'baseline';
    if ($('yoloOptions')) $('yoloOptions').hidden = $('mode').value !== 'yolo';
  };
}

if ($('file')) {
  $('file').onchange = async () => {
    uploaded = '';
    const file = $('file').files[0];
    if (!file) return;
    if (file.size > 300 * 1024 * 1024) {
      error('Tệp video vượt giới hạn 300 MB. Chọn tệp nhỏ hơn 300 MB.');
      return;
    }
    setText('uploadState', 'Đang tải và kiểm tra video…');
    if ($('start')) $('start').disabled = true;
    try {
      const form = new FormData();
      form.append('video', file);
      const r = await api('/api/upload', form);
      uploaded = r.file_id;
      setText('uploadState', 'Đã tải: ' + cleanUiText(file.name));
      error();
    } catch (e) {
      error(e.message);
      setText('uploadState', 'Tải thất bại — chọn lại tệp MP4, AVI, MOV hoặc MKV');
    } finally {
      if ($('start')) $('start').disabled = false;
    }
  };
}

const viewModeButtons = Array.from(document.querySelectorAll('.view-mode-btn'));
function syncViewModeButtons(activeMode) {
  const mode = activeMode || 'rgb';
  viewModeButtons.forEach(btn => {
    btn.setAttribute('aria-pressed', btn.dataset.view === mode ? 'true' : 'false');
  });
}

viewModeButtons.forEach(btn => {
  btn.addEventListener('click', async () => {
    const mode = btn.dataset.view || 'rgb';
    syncViewModeButtons(mode);
    try {
      await api('/api/view-mode', { view_mode: mode });
    } catch (e) {
      error(e.message);
    }
  });
});

if ($('sound')) {
  $('sound').onchange = () => {
    if ($('sound').checked) {
      audioContext ||= new (window.AudioContext || window.webkitAudioContext)();
      audioContext.resume();
    }
  };
}

function beep() {
  if (!$('sound') || !$('sound').checked || !audioContext) return;
  const oscillator = audioContext.createOscillator();
  const gain = audioContext.createGain();
  oscillator.connect(gain);
  gain.connect(audioContext.destination);
  oscillator.frequency.value = 740;
  gain.gain.value = 0.12;
  oscillator.start();
  oscillator.stop(audioContext.currentTime + 0.35);
}

async function stopMonitoring() {
  if (busy) return;
  busy = true;
  if ($('stop')) $('stop').disabled = true;
  if ($('topRunToggle')) $('topRunToggle').disabled = true;
  try {
    await api('/api/stop', {});
    error();
  } catch (e) {
    error(e.message);
  } finally {
    busy = false;
    if ($('stop')) $('stop').disabled = false;
    if ($('topRunToggle')) $('topRunToggle').disabled = false;
  }
}

if ($('settings')) {
  $('settings').onsubmit = async event => {
    event.preventDefault();
    if (busy) return;
    if ($('kind').value === 'file' && !uploaded) {
      error('Chưa có tệp video. Chọn một tệp MP4, AVI, MOV hoặc MKV trước khi bắt đầu.');
      return;
    }
    busy = true;
    if ($('start')) $('start').disabled = true;
    if ($('topRunToggle')) $('topRunToggle').disabled = true;
    error();
    try {
      await api('/api/start', {
        kind: $('kind').value,
        mode: $('mode').value,
        file_id: uploaded,
        camera_index: Number($('cameraIndex').value),
        url: $('streamUrl').value,
        min_area: Number($('minArea').value) / 100,
        confidence: Number($('confidence').value),
        confirm_seconds: Number($('confirm').value),
        clear_seconds: Number($('clear').value),
        sahi: Boolean($('sahi') && $('sahi').checked)
      });
      closeDrawers();
    } catch (e) {
      error(e.message);
    } finally {
      busy = false;
      if ($('start')) $('start').disabled = false;
      if ($('topRunToggle')) $('topRunToggle').disabled = false;
    }
  };
}

if ($('stop')) $('stop').onclick = stopMonitoring;

if ($('topRunToggle')) {
  $('topRunToggle').onclick = () => {
    if (isRunning) {
      stopMonitoring();
      return;
    }
    if ($('kind') && $('kind').value === 'file' && !uploaded) {
      openDrawer($('settingsDrawer'), $('openSettingsBtn'));
      return;
    }
    if ($('settings')) $('settings').requestSubmit();
  };
}

if ($('dismissLatestBtn')) {
  $('dismissLatestBtn').onclick = () => {
    const bar = $('latestEventBar');
    if (bar && bar.dataset.eventId) {
      dismissedEventId = Number(bar.dataset.eventId);
      bar.hidden = true;
    }
  };
}

function text(tag, value, className) {
  const e = document.createElement(tag);
  e.textContent = value;
  if (className) e.className = className;
  return e;
}

async function submitQuickReview(eventId, reviewValue, noteText = '') {
  try {
    await api(`/api/events/${eventId}/review`, { review: reviewValue, note: noteText });
    eventSignature = '';
    await refreshEvents();
  } catch (e) {
    error(e.message);
  }
}

function updateLatestEventBar(events) {
  const bar = $('latestEventBar');
  if (!bar) return;
  if (!events.length) {
    bar.hidden = true;
    delete bar.dataset.eventId;
    return;
  }
  const ev = events[0];
  bar.dataset.eventId = String(ev.id);
  if (dismissedEventId === ev.id) {
    bar.hidden = true;
    return;
  }
  bar.hidden = false;

  const thumb = $('latestEventThumb');
  if (thumb && thumb.dataset.snapshot !== ev.snapshot) {
    thumb.dataset.snapshot = ev.snapshot;
    thumb.src = '/snapshots/' + encodeURIComponent(ev.snapshot);
    thumb.alt = `Ảnh minh chứng sự kiện số ${ev.id}`;
  }

  setText('latestEventTitle', `Sự kiện #${ev.id} · ${reviews[ev.review] || ev.review}`);

  const rMeta = riskConfig[ev.risk_level] || riskConfig.LOW;
  const riskEl = $('latestEventRisk');
  if (riskEl) {
    riskEl.className = `risk-pill ${rMeta.cls}`;
    riskEl.textContent = rMeta.label;
  }

  const hasGeo = ev.lat != null && ev.lon != null;
  const geoPart = hasGeo
    ? `${Number(ev.lat).toFixed(5)}, ${Number(ev.lon).toFixed(5)}`
    : 'Chưa có tọa độ mặt đất';
  setText('latestEventMeta', `${viLabels(ev.labels)} · ${Number(ev.media_seconds).toFixed(1)} giây · ${geoPart}`);

  const focusBtn = $('latestFocusMapBtn');
  if (focusBtn) {
    focusBtn.hidden = !hasGeo;
    focusBtn.onclick = () => focusMapPoint(ev.lat, ev.lon, `Sự kiện #${ev.id}`);
  }

  const inspectBtn = $('latestInspectBtn');
  if (inspectBtn) {
    inspectBtn.hidden = !hasGeo;
    inspectBtn.onclick = () => dispatchUavInspect(ev.lat, ev.lon);
  }

  if ($('latestConfirmBtn')) {
    $('latestConfirmBtn').onclick = () => submitQuickReview(ev.id, 'confirmed', ev.note || '');
  }
  if ($('latestFalseBtn')) {
    $('latestFalseBtn').onclick = () => submitQuickReview(ev.id, 'false_alarm', ev.note || '');
  }
}

function renderEvents(events) {
  updateLatestEventBar(events);

  const pendingCount = events.filter(e => e.review === 'new').length;
  setText('eventCount', events.length);
  setText('newCount', `${pendingCount} sự kiện chưa xác nhận`);
  const badge = $('pendingBadge');
  if (badge) {
    badge.hidden = pendingCount <= 0;
    badge.textContent = pendingCount > 99 ? '99+' : String(pendingCount);
  }

  const eventsHost = $('events');
  if (!eventsHost) return;
  const signature = JSON.stringify(events);
  if (signature === eventSignature || eventsHost.contains(document.activeElement)) return;
  eventSignature = signature;
  eventsHost.replaceChildren();
  if ($('empty')) $('empty').hidden = events.length > 0;

  events.forEach(event => {
    const card = text('article', '', 'event-card');
    const link = document.createElement('a');
    const img = document.createElement('img');
    link.href = '/snapshots/' + encodeURIComponent(event.snapshot);
    link.target = '_blank';
    link.rel = 'noopener';
    link.setAttribute('aria-label', `Mở ảnh minh chứng sự kiện số ${event.id} trong thẻ mới`);
    img.src = link.href;
    img.loading = 'lazy';
    img.alt = `Ảnh minh chứng sự kiện số ${event.id}`;
    link.append(img);
    card.append(link);

    const body = text('div', '', 'event-body');
    const title = text('div', '', 'event-title');
    const titleLeft = text('div', '', 'event-title-left');
    titleLeft.append(text('b', `Sự kiện #${event.id}`));
    const rMeta = riskConfig[event.risk_level] || riskConfig.LOW;
    titleLeft.append(text('span', rMeta.label, `risk-pill ${rMeta.cls}`));
    title.append(titleLeft, text('span', reviews[event.review], 'badge'));
    body.append(title);

    const createdDate = new Date(event.created_at);
    const formattedDate = Number.isNaN(createdDate.getTime())
      ? event.created_at
      : dateFormatter.format(createdDate);
    body.append(text('p', formattedDate, 'tabular'));

    const metricLine = event.mode === 'baseline'
      ? `Đa đặc trưng · ${viLabels(event.labels)} · diện tích ${(Number(event.score) * 100).toFixed(2)}%`
      : `YOLO · ${viLabels(event.labels)} · độ tin cậy ${Number(event.score).toFixed(2)}`;
    body.append(text('p', metricLine, 'tabular'));
    body.append(text('p', `${cleanUiText(event.source)} · mốc ${Number(event.media_seconds).toFixed(1)} giây`, 'tabular'));

    if (event.lat != null && event.lon != null) {
      const altTxt = event.uav_alt != null ? ` · UAV cao ${Number(event.uav_alt).toFixed(1)}m` : '';
      body.append(text('p', `Vị trí cháy mặt đất: ${Number(event.lat).toFixed(5)}, ${Number(event.lon).toFixed(5)}${altTxt}`, 'event-geo tabular'));
    }

    const note = document.createElement('input');
    note.type = 'text';
    note.name = `note-${event.id}`;
    note.autocomplete = 'off';
    note.placeholder = 'Ví dụ: Khói lửa tại bìa rừng phía Đông';
    note.value = event.note || '';
    note.maxLength = 1000;
    note.setAttribute('aria-label', `Ghi chú kiểm tra cho sự kiện số ${event.id}`);
    body.append(note);

    const actions = text('div', '', 'event-actions');
    [['confirmed', 'Xác nhận đúng'], ['false_alarm', 'Báo nhầm']].forEach(([review, label]) => {
      const b = text('button', label);
      b.type = 'button';
      b.onclick = async () => {
        try {
          await api(`/api/events/${event.id}/review`, { review, note: note.value });
          document.activeElement.blur();
          eventSignature = '';
          await refreshEvents();
        } catch (e) {
          error(e.message);
        }
      };
      actions.append(b);
    });
    if (event.lat != null && event.lon != null) {
      const mapBtn = text('button', 'Xem trên bản đồ');
      mapBtn.type = 'button';
      mapBtn.onclick = () => focusMapPoint(event.lat, event.lon, `Sự kiện #${event.id}`);
      actions.append(mapBtn);
    }
    body.append(actions);
    card.append(body);
    eventsHost.append(card);
  });
}

async function refreshEvents() {
  renderEvents(await api('/api/events'));
}

async function poll() {
  try {
    const s = await api('/api/status');
    isRunning = Boolean(s.running);

    const topBtn = $('topRunToggle');
    if (topBtn) {
      topBtn.textContent = isRunning ? 'Dừng' : 'Bắt đầu';
      topBtn.classList.toggle('is-running', isRunning);
    }

    const stateEl = $('state');
    if (stateEl) {
      stateEl.textContent = labels[s.state] || cleanUiText(s.state);
      stateEl.style.color = s.state === 'ALERT'
        ? 'var(--color-danger-solid)'
        : s.state === 'ERROR'
          ? 'var(--color-danger-text)'
          : 'var(--color-accent-solid)';
    }

    const risk = s.risk || { code: 'LOW', label: 'Cấp 1 · An toàn', detail: '' };
    const rMeta = riskConfig[risk.code] || riskConfig.LOW;
    const riskBadge = $('riskBadge');
    if (riskBadge) {
      riskBadge.className = `risk-pill ${rMeta.cls}`;
      riskBadge.textContent = cleanUiText(risk.label || rMeta.label);
    }

    setText('fps', s.fps);
    setText('count', s.count);
    setText('detectorSummary', cleanUiText(s.detector) || 'Sẵn sàng kết nối');
    setText('sourceLabel', cleanUiText(s.source));
    syncViewModeButtons(s.view_mode);

    const thermalBadge = $('thermalBadge');
    const thermalSep = $('thermalSep');
    const showThermal = Boolean(s.thermal_active && s.max_temp_c != null);
    if (thermalBadge) {
      thermalBadge.hidden = !showThermal;
      if (showThermal) thermalBadge.textContent = `Đỉnh ${Math.round(Number(s.max_temp_c))}°C`;
    }
    if (thermalSep) {
      thermalSep.hidden = !showThermal;
    }

    const mins = String(Math.floor(Number(s.media_seconds || 0) / 60)).padStart(2, '0');
    const secs = String(Math.floor(Number(s.media_seconds || 0) % 60)).padStart(2, '0');
    setText('mediaTime', `${mins}:${secs}`);
    if ($('alarm')) $('alarm').hidden = s.state !== 'ALERT';

    const liveEl = $('liveNote');
    if (liveEl) {
      liveEl.classList.toggle('is-running', isRunning);
      const span = liveEl.querySelector('.live-text');
      if (span) {
        span.textContent = isRunning ? 'Đang giám sát' : (labels[s.state] || 'Chờ nguồn');
      }
    }

    if (s.error) error(s.error);
    if (lastEvent !== null && s.last_event_id > lastEvent) beep();
    lastEvent = s.last_event_id;

    let tel = null;
    if (!isRunning) {
      try {
        tel = await api('/api/telemetry');
      } catch (_) {}
    }

    const activeUav = s.uav || (tel && tel.connected ? tel : null);
    if (activeUav && activeUav.lat != null && activeUav.lon != null) {
      setText('uavCoords', `${Number(activeUav.lat).toFixed(5)}, ${Number(activeUav.lon).toFixed(5)}`);
      const originTxt = activeUav.simulated ? 'DEMO' : 'MAVLink';
      const altTxt = `Cao ${Math.round(Number(activeUav.alt_rel || 0))}m`;
      const batTxt = `Pin ${activeUav.battery ?? 100}%`;
      setText('uavFlight', `${originTxt} · ${altTxt} · Hướng ${Math.round(Number(activeUav.heading || 0))}° · ${batTxt}`);

      const im = s.inspect_mission;
      if (im && im.active) {
        const phase = im.mission_state === 'INSPECTING' ? 'Đang soi cận cảnh' : 'Đang bay tới điểm cháy';
        setText('topTelemetry', `${altTxt} · ${phase}`);
        setText('uavMissionPill', `${phase} · cao ${Number(im.alt_m || 15).toFixed(0)} m`);
      } else {
        setText('topTelemetry', `${altTxt} · ${batTxt}`);
        setText('uavMissionPill', `${cleanUiText(activeUav.mode || 'GUIDED')} · ${activeUav.simulated ? 'Mô phỏng' : 'Trực tuyến'}`);
      }
    } else {
      setText('uavCoords', 'Chờ tín hiệu GPS');
      setText('uavFlight', 'Chưa có tín hiệu MAVLink');
      setText('topTelemetry', isRunning ? cleanUiText(s.source) : 'Chưa kết nối');
      setText('uavMissionPill', 'Tuần tra tự động');
    }

    updateTacticalMap(s, tel);
    if (lastFetchedEventId === null || s.last_event_id !== lastFetchedEventId) {
      await refreshEvents();
      lastFetchedEventId = s.last_event_id;
    }
  } catch (e) {
    error('Không kết nối được máy chủ cục bộ. Kiểm tra tiến trình python app.py và thử lại.');
  }
  setTimeout(poll, 800);
}

const video = $('video');
let streamReconnectTimer = null;
if (video) {
  video.addEventListener('error', () => {
    if (streamReconnectTimer) return;
    streamReconnectTimer = setTimeout(() => {
      streamReconnectTimer = null;
      video.src = '/api/stream?t=' + Date.now();
    }, 1200);
  });
}

initTacticalMap();
initDraggablePipMap();
poll();
