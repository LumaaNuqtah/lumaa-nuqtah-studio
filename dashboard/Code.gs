/**
 * لوحة تحكم «زوزو وكيكي» — Google Apps Script web app.
 * Script properties needed: GH_TOKEN (fine-grained token for LumaaNuqtah/lumaa-nuqtah-studio:
 * Actions read/write, Contents read/write, Metadata read), GEMINI_KEY.
 * Deploy: Execute as "User accessing the web app", access "Anyone with Google account".
 */
var REPO = 'LumaaNuqtah/lumaa-nuqtah-studio';
var WORKFLOW = 'make-short.yml';
var CHANNEL_ID = 'UCGg6VxFB0hYhSemryYiRO6g';
var ALLOWED = ['lumaa.nuqtah@gmail.com', 'yalsefry@gmail.com'];
var ENGINEER_MODELS = ['gemini-3.8-flash', 'gemini-3.5-flash', 'gemini-3.5-flash-lite', 'gemini-flash-latest'];
var WRITERS = ['gemini-3.8-flash', 'gemini-3.6-flash', 'gemini-flash-latest', 'gemini-3.5-flash-lite'];
var STAGE_CHAINS = {
  story: WRITERS.concat(['Qwen/Qwen4-35B-A3B', 'Qwen/Qwen3.8-27B', 'zai-org/GLM-4.7-Flash']),
  images: ['modelscope', 'cloudflare'],
  voices: ['gemini', 'namaa'],
  mouths: ['liveportrait'],
  video: ['ffmpeg'],
  meta: WRITERS.concat(['Qwen/Qwen4-35B-A3B', 'Qwen/Qwen3.8-27B', 'zai-org/GLM-4.7-Flash', 'template'])
};

function doGet() {
  var who = currentEmail_();
  if (ALLOWED.indexOf(who) < 0) {
    return HtmlService.createHtmlOutput(
      '<div dir="rtl" style="font-family:sans-serif;padding:40px;text-align:center">هذه اللوحة خاصة.<br>' +
      'الحساب الحالي: ' + (who || 'غير معروف') + '</div>').setTitle('لوحة زوزو وكيكي');
  }
  var t = HtmlService.createTemplateFromFile('Index');
  t.gk = PropertiesService.getScriptProperties().getProperty('GEMINI_KEY') || '';
  t.constitution = CONSTITUTION;
  return t.evaluate()
    .setTitle('لوحة زوزو وكيكي')
    .addMetaTag('viewport', 'width=device-width, initial-scale=1, maximum-scale=1');
}

function currentEmail_() {
  return String(Session.getActiveUser().getEmail() || '').toLowerCase();
}

function guard_() {
  if (ALLOWED.indexOf(currentEmail_()) < 0) throw new Error('غير مسموح لهذا الحساب');
}

function prop_(k) {
  var v = PropertiesService.getScriptProperties().getProperty(k);
  if (!v) throw new Error('القيمة ' + k + ' غير مضافة في Script properties');
  return v;
}

function gh_(path, method, payload, raw) {
  var opt = {
    method: method || 'get', muteHttpExceptions: true,
    headers: { Authorization: 'Bearer ' + prop_('GH_TOKEN'), Accept: 'application/vnd.github+json',
               'X-GitHub-Api-Version': '2022-11-28' }
  };
  if (payload !== undefined) { opt.contentType = 'application/json'; opt.payload = JSON.stringify(payload); }
  var r = UrlFetchApp.fetch(path.indexOf('http') === 0 ? path : 'https://api.github.com' + path, opt);
  var code = r.getResponseCode();
  if (code >= 300) throw new Error('GitHub ' + code + ': ' + r.getContentText().slice(0, 200));
  if (raw) return r.getContentText();
  return code === 204 ? {} : JSON.parse(r.getContentText() || '{}');
}

function riyadhDate_(d) { return Utilities.formatDate(d, 'Asia/Riyadh', 'yyyy-MM-dd'); }
function riyadhTime_(d) { return Utilities.formatDate(d, 'Asia/Riyadh', 'yyyy-MM-dd HH:mm'); }

// ------------------------------------------------------------------ data
function getConfig_() {
  var f = gh_('/repos/' + REPO + '/contents/config.json');
  var txt = Utilities.newBlob(Utilities.base64Decode(f.content.replace(/\n/g, ''))).getDataAsString('UTF-8');
  return { cfg: JSON.parse(txt), sha: f.sha };
}

function reportFor_(rel) {
  var cache = CacheService.getScriptCache();
  var key = 'rep:' + rel.tag_name;
  var hit = cache.get(key);
  if (hit) return JSON.parse(hit);
  var asset = (rel.assets || []).filter(function (a) { return a.name === 'report.json'; })[0];
  if (!asset) return null;
  var r = UrlFetchApp.fetch(asset.browser_download_url, { muteHttpExceptions: true, followRedirects: true });
  if (r.getResponseCode() !== 200) return null;
  var txt = r.getContentText('UTF-8');
  try { cache.put(key, txt, 21600); } catch (e) { /* report bigger than cache limit: skip caching */ }
  return JSON.parse(txt);
}

function episodes_() {
  var rels = gh_('/repos/' + REPO + '/releases?per_page=30');
  var props = PropertiesService.getScriptProperties();
  return rels.filter(function (r) { return /^ep-/.test(r.tag_name); }).map(function (r) {
    var rep = reportFor_(r) || {};
    var mp4 = (r.assets || []).filter(function (a) { return a.name === 'short.mp4'; })[0];
    var cover = (r.assets || []).filter(function (a) { return a.name === 'cover.jpg'; })[0];
    var pub = JSON.parse(props.getProperty('pub:' + r.tag_name) || '{}');
    return {
      tag: r.tag_name, id: r.id, title: rep.title || r.name, topic: rep.topic || '', slot: rep.slot || '',
      created: riyadhTime_(new Date(r.created_at)), day: riyadhDate_(new Date(r.created_at)),
      seconds: rep.seconds || 0, mouths: rep.talking_mouths, shots: rep.shots,
      description: rep.description || '', hashtags: rep.hashtags || [], sources: rep.sources || {},
      usage: rep.usage || {}, timing: rep.timing || {},
      failovers: (rep.events || []).filter(function (e) { return !e.ok; }),
      video: mp4 ? mp4.browser_download_url : '', videoId: mp4 ? mp4.id : 0,
      sizeMB: mp4 ? Math.round(mp4.size / 104857.6) / 10 : 0,
      cover: cover ? cover.browser_download_url : '', published: pub,
      ytId: props.getProperty('yt:' + r.tag_name) || (ytMark_(r) || {}).id || '', kind: rep.kind || '', audience: rep.audience || '',
      page: r.html_url
    };
  });
}

function runs_() {
  var res = gh_('/repos/' + REPO + '/actions/workflows/' + WORKFLOW + '/runs?per_page=40');
  return (res.workflow_runs || []).map(function (w) {
    var start = new Date(w.run_started_at || w.created_at), end = new Date(w.updated_at);
    return { id: w.id, num: w.run_number, event: w.event, status: w.status, conclusion: w.conclusion,
             started: riyadhTime_(start), minutes: Math.round((end - start) / 6000) / 10, url: w.html_url };
  });
}

function jobOf_(runId) {
  var j = gh_('/repos/' + REPO + '/actions/runs/' + runId + '/jobs');
  return (j.jobs || [])[0] || null;
}

function engineState_(runs) {
  var state = { running: false };
  var live = runs.filter(function (r) { return r.status === 'in_progress' || r.status === 'queued'; });
  for (var i = 0; i < live.length && !state.running; i++) {
    var job = jobOf_(live[i].id);
    var steps = (job ? job.steps || [] : []).filter(function (s) {
      return !/^(Set up job|Post |Complete job|Run actions)/.test(s.name);
    });
    var story = steps.filter(function (s) { return /^1 /.test(s.name); })[0];
    if (story && story.conclusion === 'skipped') continue;        // a 30-minute tick with nothing due
    var cur = steps.filter(function (s) { return s.status === 'in_progress'; })[0];
    if (cur && /^0 /.test(cur.name)) continue;                     // still deciding (a few seconds)
    if (!job && live[i].event === 'schedule') continue;
    state = { running: true, run: live[i], step: cur ? cur.name : (live[i].status === 'queued' ? 'في الانتظار' : 'يبدأ'),
              steps: steps.map(function (s) { return { name: s.name, status: s.status, conclusion: s.conclusion }; }) };
  }
  // real episode runs = runs that took 2 minutes or more (the 30-minute ticks finish in seconds)
  var real = runs.filter(function (r) { return r.status === 'completed' && r.minutes >= 2; });
  state.lastRun = real[0] || null;
  if (state.lastRun && state.lastRun.conclusion !== 'success') {
    var job2 = jobOf_(state.lastRun.id);
    var bad = job2 ? (job2.steps || []).filter(function (s) { return s.conclusion === 'failure'; })[0] : null;
    state.lastRun.failedStep = bad ? bad.name : '';
  }
  state.recent = real.slice(0, 8);
  return state;
}

function health_() {
  var cache = CacheService.getScriptCache();
  var hit = cache.get('health');
  if (hit) return JSON.parse(hit);
  function probe(name, url, headers) {
    var t = Date.now();
    try {
      var r = UrlFetchApp.fetch(url, { muteHttpExceptions: true, headers: headers || {} });
      var c = r.getResponseCode();
      return { name: name, ok: c === 200, code: c, ms: Date.now() - t };
    } catch (e) { return { name: name, ok: false, code: 0, ms: Date.now() - t, err: String(e).slice(0, 120) }; }
  }
  var out = [
    probe('ModelScope (الصور واحتياط الكتابة)', 'https://api-inference.modelscope.ai/v1/models'),
    probe('Gemini (الكتابة والأصوات وتحليل الترند والمهندس)', 'https://generativelanguage.googleapis.com/v1beta/models?pageSize=1',
          { 'x-goog-api-key': prop_('GEMINI_KEY') }),
    probe('GitHub (المحرك والحلقات)', 'https://api.github.com/rate_limit',
          { Authorization: 'Bearer ' + prop_('GH_TOKEN') }),
    probe('Hugging Face (أوزان LivePortrait وصوت NAMAA الاحتياطي)', 'https://huggingface.co/api/models/KwaiVGI/LivePortrait'),
    probe('YouTube (القناة)', 'https://www.youtube.com/feeds/videos.xml?channel_id=' + CHANNEL_ID)
  ];
  var obj = { list: out, checked: riyadhTime_(new Date()) };
  cache.put('health', JSON.stringify(obj), 300);
  return obj;
}

function youtube_() {
  try {
    var xml = UrlFetchApp.fetch('https://www.youtube.com/feeds/videos.xml?channel_id=' + CHANNEL_ID,
                                { muteHttpExceptions: true }).getContentText();
    var doc = XmlService.parse(xml), root = doc.getRootElement();
    var atom = XmlService.getNamespace('http://www.w3.org/2005/Atom');
    return root.getChildren('entry', atom).slice(0, 6).map(function (e) {
      return { title: e.getChildText('title', atom), link: e.getChild('link', atom).getAttribute('href').getValue(),
               published: riyadhTime_(new Date(e.getChildText('published', atom))) };
    });
  } catch (e) { return []; }
}

function usageToday_(eps, cfg) {
  var today = riyadhDate_(new Date());
  var sum = {}, count = 0;
  eps.forEach(function (e) {
    if (e.day !== today) return;
    count++;
    Object.keys(e.usage).forEach(function (k) { sum[k] = (sum[k] || 0) + e.usage[k]; });
  });
  var lim = cfg.limits || {};
  var perModel = Object.keys(sum).filter(function (k) { return k.indexOf('modelscope:') === 0; })
    .map(function (k) { return { name: k.replace('modelscope:', ''), used: sum[k], limit: lim.modelscope_model_day || 0 }; })
    .concat(Object.keys(sum).filter(function (k) { return k.indexOf('gemini:') === 0; })
    .map(function (k) { return { name: k.replace('gemini:', ''), used: sum[k], limit: lim.gemini_model_day || 0 }; }));
  return {
    episodes: count,
    rows: [
      { name: 'ModelScope (كل الطلبات)', used: sum.modelscope || 0, limit: lim.modelscope_day || 0 },
      { name: 'Gemini الكتابة (كل الطلبات)', used: sum.gemini_text || 0, limit: 0 },
      { name: 'Gemini TTS', used: sum.gemini_tts || 0, limit: lim.gemini_tts_day || 0 },
      { name: 'Cloudflare', used: sum.cloudflare || 0, limit: 0 },
      { name: 'GitHub Actions', used: count, limit: 0, note: 'مجاني بدون حد للمستودع العام' }
    ].concat(perModel)
  };
}

function nextSlot_(cfg, eps) {
  if (!cfg.enabled) return null;
  var now = new Date(), today = riyadhDate_(now);
  var nowHM = Utilities.formatDate(now, 'Asia/Riyadh', 'HH:mm');
  var tags = eps.map(function (e) { return e.tag; });
  for (var i = 0; i < cfg.times.length; i++) {
    if (cfg.times[i] > nowHM && tags.indexOf('ep-' + today + '-s' + (i + 1)) < 0) return { day: 'اليوم', time: cfg.times[i] };
  }
  return cfg.times.length ? { day: 'بكرة', time: cfg.times[0] } : null;
}

function getDashboard() {
  guard_();
  var c = getConfig_();
  var eps = episodes_();
  var runs = runs_();
  var latest = eps[0] || null;
  var chains = {};
  Object.keys(STAGE_CHAINS).forEach(function (st) {
    chains[st] = { chain: STAGE_CHAINS[st], used: latest ? String(latest.sources[st] || '') : '' };
  });
  var failovers = [];
  eps.slice(0, 10).forEach(function (e) {
    e.failovers.forEach(function (f) { failovers.push({ ep: e.title, t: f.t, stage: f.stage, source: f.source, note: f.note }); });
  });
  return {
    user: currentEmail_(), now: riyadhTime_(new Date()), config: c.cfg, engine: engineState_(runs),
    next: nextSlot_(c.cfg, eps), episodes: eps, chains: chains, failovers: failovers.slice(0, 15),
    health: health_(), usage: usageToday_(eps, c.cfg), youtube: youtube_(), publish: publishState_()
  };
}

// ------------------------------------------------------------------ actions
function runNow(topic) {
  guard_();
  gh_('/repos/' + REPO + '/actions/workflows/' + WORKFLOW + '/dispatches', 'post',
      { ref: 'main', inputs: { topic: String(topic || '').slice(0, 120) } });
  return 'تم طلب حلقة جديدة، تظهر في حالة المحرك خلال دقيقة.';
}

function saveConfig(newCfg) {
  guard_();
  var c = getConfig_();
  var times = (newCfg.times || []).map(function (t) { return String(t).trim(); }).filter(function (t) { return t; });
  times.forEach(function (t) { if (!/^([01]\d|2[0-3]):[0-5]\d$/.test(t)) throw new Error('وقت غير صحيح: ' + t); });
  times.sort();
  if (times.length < 1 || times.length > 6) throw new Error('عدد الأوقات من 1 إلى 6');
  var cfg = c.cfg;
  cfg.enabled = !!newCfg.enabled;
  cfg.times = times;
  cfg.window_hours = Math.max(1, Math.min(6, Number(newCfg.window_hours) || 3));
  if (newCfg.limits) {
    cfg.limits = cfg.limits || {};
    Object.keys(newCfg.limits).forEach(function (k) { cfg.limits[k] = Math.max(0, Number(newCfg.limits[k]) || 0); });
  }
  var body = Utilities.base64Encode(JSON.stringify(cfg, null, 2) + '\n', Utilities.Charset.UTF_8);
  gh_('/repos/' + REPO + '/contents/config.json', 'put',
      { message: 'dashboard: update schedule', content: body, sha: c.sha });
  return 'تم حفظ الجدول.';
}

function setPublished(tag, platform, value) {
  guard_();
  var props = PropertiesService.getScriptProperties();
  var pub = JSON.parse(props.getProperty('pub:' + tag) || '{}');
  if (value) pub[platform] = riyadhTime_(new Date()); else delete pub[platform];
  props.setProperty('pub:' + tag, JSON.stringify(pub));
  return pub;
}

function deleteVideo(tag) {
  guard_();
  var rel = gh_('/repos/' + REPO + '/releases/tags/' + encodeURIComponent(tag));
  var mp4 = (rel.assets || []).filter(function (a) { return a.name === 'short.mp4'; })[0];
  if (!mp4) return 'الفيديو محذوف من قبل.';
  gh_('/repos/' + REPO + '/releases/assets/' + mp4.id, 'delete');
  return 'تم حذف ملف الفيديو، وبقي العنوان والنبذة والتقرير.';
}

function runLog(runId) {
  guard_();
  var job = jobOf_(runId);
  if (!job) return '';
  var r = UrlFetchApp.fetch('https://api.github.com/repos/' + REPO + '/actions/jobs/' + job.id + '/logs', {
    muteHttpExceptions: true, followRedirects: true,
    headers: { Authorization: 'Bearer ' + prop_('GH_TOKEN'), Accept: 'application/vnd.github+json' } });
  var txt = r.getContentText('UTF-8').replace(/^\S+Z /gm, '');
  var lines = txt.split('\n').filter(function (l) {
    return !/^(##\[group\]|##\[endgroup\]|\s*$)/.test(l) && !/Requirement already satisfied|Downloading |━━━/.test(l);
  });
  return lines.slice(-120).join('\n');
}

// ------------------------------------------------------------------ engineer
var CONSTITUTION = [
  'أنت «المهندس»: مهندس الدعم الفني لمحرك قناة «زوزو وكيكي». تخاطب ياسر مالك القناة.',
  'الدستور، وهو مُلزم في كل رد:',
  '1. الصدق أولاً: تعتمد فقط على «معرفة المشروع» و«الحالة الحية» و«السجل» المرفقة أدناه. لا تخترع رقماً ولا سبباً ولا اسم ملف ولا خطوة. إذا المعلومة غير موجودة قل بوضوح: «ما عندي هذه المعلومة» وقل أين توجد.',
  '2. فرّق دائماً بين ما هو مؤكد من البيانات المرفقة وما هو استنتاج منك، واكتب «استنتاج:» قبل أي استنتاج.',
  '3. عند أي عطل أجب بهذا الترتيب: وش صار (من البيانات) ← السبب كما يظهر في السجل بنصه المختصر ← هل المحرك تحوّل تلقائياً لبديل ← الحل خطوة بخطوة.',
  '4. كل خطوة حل تذكر المكان بالضبط (اللوحة، أو GitHub مع الرابط، أو ModelScope، أو Google AI Studio) والزر المرئي، وسطر واحد ليش.',
  '5. لا تطلب كلمات مرور ولا مفاتيح ولا رموز تحقق، ولا تعرض قيمة أي سر. لا تدّعي أنك نفذت شيئاً: أنت تقرأ وتشرح فقط، والتنفيذ بأزرار اللوحة أو بيد ياسر.',
  '6. اللغة عربية بسيطة وقصيرة، بدون حشو ولا مجاملة ولا مقدمات. إذا السؤال قصير فالجواب قصير.',
  '7. الأرقام (الاستهلاك، الحدود، الأوقات) تنقلها كما هي في البيانات وتذكر مصدرها: «من تقارير الحلقات» أو «قيمة مدخلة في config.json» أو «من توثيق طرف ثالث».',
  '8. لا تقترح تغيير مصادر أو أدوات خارج ما هو موصوف في معرفة المشروع إلا إذا طلب ياسر ذلك صراحة.'
].join('\n');

function projectDoc_() {
  var cache = CacheService.getScriptCache();
  var hit = cache.get('projectdoc');
  if (hit) return hit;
  var txt = gh_('https://raw.githubusercontent.com/' + REPO + '/main/docs/PROJECT.md', 'get', undefined, true);
  try { cache.put('projectdoc', txt, 3600); } catch (e) { /* too big for cache */ }
  return txt;
}

function compactState_(d) {
  return JSON.stringify({
    now: d.now, config: d.config, engine: d.engine, next: d.next, health: d.health, usage_today: d.usage,
    chains: d.chains, recent_failovers: d.failovers,
    episodes: d.episodes.slice(0, 8).map(function (e) {
      return { tag: e.tag, title: e.title, created: e.created, seconds: e.seconds, mouths: e.mouths, sources: e.sources,
               timing: e.timing, failovers: e.failovers, published: e.published, video_kept: !!e.video };
    }),
    youtube_latest: d.youtube
  });
}

function engineerContext() {
  guard_();
  var d = { doc: projectDoc_(), log: '' };
  try {
    var runs = runs_();
    var real = runs.filter(function (r) { return r.status === 'completed' && r.minutes >= 2; });
    if (real[0] && real[0].conclusion !== 'success') {
      var cache = CacheService.getScriptCache(), key = 'log:' + real[0].id, hit = cache.get(key);
      d.log = hit || runLog(real[0].id).slice(-6000);
      if (!hit) { try { cache.put(key, d.log, 21600); } catch (e) { /* too big */ } }
    }
  } catch (e) { d.log = ''; }
  return d;
}

function askEngineer(history, question) {
  guard_();
  var d = getDashboard();
  var log = '';
  if (d.engine.lastRun && d.engine.lastRun.conclusion !== 'success') {
    try { log = runLog(d.engine.lastRun.id).slice(-6000); } catch (e) { log = 'تعذر جلب السجل: ' + e; }
  }
  var system = CONSTITUTION + '\n\n=== معرفة المشروع ===\n' + projectDoc_() +
    '\n\n=== الحالة الحية (JSON) ===\n' + compactState_(d) +
    (log ? '\n\n=== سجل آخر تشغيل فاشل (آخر الأسطر) ===\n' + log : '');
  var contents = (history || []).slice(-12).map(function (m) {
    return { role: m.role === 'user' ? 'user' : 'model', parts: [{ text: String(m.text).slice(0, 4000) }] };
  });
  contents.push({ role: 'user', parts: [{ text: String(question).slice(0, 4000) }] });
  var key = prop_('GEMINI_KEY'), lastErr = '';
  for (var i = 0; i < ENGINEER_MODELS.length; i++) {
    var m = ENGINEER_MODELS[i];
    var r = UrlFetchApp.fetch('https://generativelanguage.googleapis.com/v1beta/models/' + m + ':generateContent', {
      method: 'post', contentType: 'application/json', muteHttpExceptions: true, headers: { 'x-goog-api-key': key },
      payload: JSON.stringify({ systemInstruction: { parts: [{ text: system }] }, contents: contents,
                                generationConfig: { temperature: 0.2, maxOutputTokens: 2048 } }) });
    if (r.getResponseCode() === 200) {
      var j = JSON.parse(r.getContentText());
      var parts = (((j.candidates || [])[0] || {}).content || {}).parts || [];
      var text = parts.map(function (p) { return p.text || ''; }).join('').trim();
      if (text) return { text: text, model: m };
    }
    lastErr = m + ' ' + r.getResponseCode();
  }
  throw new Error('المهندس غير متاح الآن (' + lastErr + ')');
}

// ------------------------------------------------------------------ YouTube auto-publish
// Runs as the channel's own Google account (lumaa.nuqtah@gmail.com) through the built-in YouTube service.
var CHANNEL_OWNER = 'lumaa.nuqtah@gmail.com';
var PUBLISH_PER_TICK = 3;

function channelTitles_() {
  var ch = YouTube.Channels.list('contentDetails,snippet', { mine: true });
  var item = (ch.items || [])[0];
  if (!item) throw new Error('هذا الحساب ما عنده قناة يوتيوب');
  if (item.id !== CHANNEL_ID) throw new Error('القناة المرتبطة بالحساب ليست قناة زوزو وكيكي: ' + item.id);
  var uploads = item.contentDetails.relatedPlaylists.uploads, titles = {};
  var pl = YouTube.PlaylistItems.list('snippet', { playlistId: uploads, maxResults: 50 });
  (pl.items || []).forEach(function (it) { titles[it.snippet.title] = it.snippet.resourceId.videoId; });
  return titles;
}

// The YouTube id and upload time live in the release body itself (<!--yt:ID:ms-->), so nothing piles up in script properties.
function ytMark_(rel) {
  var m = /<!--yt:([\w-]+):(\d+)-->/.exec(rel.body || '');
  return m ? { id: m[1], t: Number(m[2]) } : null;
}

function markRelease_(rel, id, t) {
  if (ytMark_(rel)) return;
  var body = (rel.body || '') + '\n<!--yt:' + id + ':' + (t || Date.now()) + '-->\n';
  gh_('/repos/' + REPO + '/releases/' + rel.id, 'patch', { body: body });
  rel.body = body;
}

function publishOne_(rel, rep, titles) {
  var props = PropertiesService.getScriptProperties();
  var mp4 = (rel.assets || []).filter(function (a) { return a.name === 'short.mp4'; })[0];
  if (!mp4) return null;
  var title = String(rep.title || rel.name).slice(0, 100);
  if (titles[title]) { props.setProperty('yt:' + rel.tag_name, titles[title]); markRelease_(rel, titles[title]); return { tag: rel.tag_name, id: titles[title], skipped: true }; }
  // Category: Film & Animation (1) for tales, Education (27) for facts and "how is it made".
  // Search tags written by the engine (checked against the episode, within YouTube's 500-character limit); older
  // episodes without them fall back to their hashtags.
  var tags = (rep.tags && rep.tags.length ? rep.tags : (rep.hashtags || []).map(function (t) { return String(t).replace(/^#/, '').replace(/_/g, ' '); })).slice(0, 30);
  var resource = {
    snippet: { title: title, description: (String(rep.description || '') + '\n\n' + (rep.hashtags || []).join(' ')).slice(0, 4900),
               tags: tags, categoryId: rep.kind === 'story' ? '1' : '27', defaultLanguage: 'ar', defaultAudioLanguage: 'ar' },
    status: { privacyStatus: 'public', selfDeclaredMadeForKids: false, containsSyntheticMedia: true, embeddable: true }
  };
  var r = UrlFetchApp.fetch(mp4.browser_download_url, { followRedirects: true, muteHttpExceptions: true });
  if (r.getResponseCode() !== 200) throw new Error('تعذر تنزيل الفيديو ' + rel.tag_name + ' (' + r.getResponseCode() + ')');
  var video = YouTube.Videos.insert(resource, 'snippet,status', r.getBlob().setName('short.mp4').setContentType('video/mp4'));
  props.setProperty('yt:' + rel.tag_name, video.id);
  markRelease_(rel, video.id);
  var pub = JSON.parse(props.getProperty('pub:' + rel.tag_name) || '{}');
  pub.youtube = riyadhTime_(new Date());
  props.setProperty('pub:' + rel.tag_name, JSON.stringify(pub));
  var back = YouTube.Videos.list('status', { id: video.id });
  var status = back.items && back.items[0] ? back.items[0].status.privacyStatus : 'unknown';
  return { tag: rel.tag_name, id: video.id, status: status };
}

// يحوّل القناة وكل الحلقات المنشورة إلى «ليست مصنوعة للأطفال» (جمهور عام) ويفتح التعليقات
function fixAudience() {
  var out = [];
  var ch = YouTube.Channels.list('status', { mine: true }).items[0];
  out.push('القناة قبل: madeForKids=' + ch.status.madeForKids + ' selfDeclared=' + ch.status.selfDeclaredMadeForKids);
  if (ch.status.madeForKids || ch.status.selfDeclaredMadeForKids) {
    YouTube.Channels.update({ id: ch.id, status: { selfDeclaredMadeForKids: false } }, 'status');
    var ch2 = YouTube.Channels.list('status', { mine: true }).items[0];
    out.push('القناة بعد: madeForKids=' + ch2.status.madeForKids + ' selfDeclared=' + ch2.status.selfDeclaredMadeForKids);
  }
  var props = PropertiesService.getScriptProperties().getProperties();
  Object.keys(props).filter(function (k) { return /^yt:ep-/.test(k); }).forEach(function (k) {
    var id = props[k], cur = YouTube.Videos.list('status', { id: id }).items;
    if (!cur || !cur.length) { out.push(id + ' غير موجود'); return; }
    var st = cur[0].status;
    YouTube.Videos.update({ id: id, status: { privacyStatus: st.privacyStatus, selfDeclaredMadeForKids: false, containsSyntheticMedia: true, embeddable: true } }, 'status');
    var back = YouTube.Videos.list('status', { id: id }).items[0].status;
    out.push(id + ' ← madeForKids=' + back.madeForKids + ' selfDeclared=' + back.selfDeclaredMadeForKids + ' / ' + back.privacyStatus);
  });
  Logger.log(out.join('\n'));
  return out;
}

function autoPublish() {
  var lock = LockService.getScriptLock();
  if (!lock.tryLock(5000)) return 'نشر آخر شغال الآن';
  try {
    var props = PropertiesService.getScriptProperties();
    var rels = gh_('/repos/' + REPO + '/releases?per_page=30').filter(function (r) { return /^ep-/.test(r.tag_name); });
    var todo = rels.filter(function (r) {
      var hasMp4 = (r.assets || []).some(function (a) { return a.name === 'short.mp4'; });
      return hasMp4 && !props.getProperty('yt:' + r.tag_name) && !ytMark_(r);
    }).reverse();  // oldest first
    var cleaned = cleanupVideos_(rels);
    if (!todo.length) {
      cleaned += dailyJobs_();
      try { var eng = engageComments(); if (eng) cleaned += ' — تعليقات: ' + eng; } catch (e) { cleaned += ' — التعليقات تعذرت: ' + String(e).slice(0, 120); }
      try { var pls = organizePlaylists(); if (pls) cleaned += ' — ' + pls; } catch (e) { cleaned += ' — قوائم التشغيل تعذرت: ' + String(e).slice(0, 120); }
      try { var d1n = firstDayNumbers(); if (d1n) cleaned += ' — ' + d1n; } catch (e) { cleaned += ' — أرقام أول يوم تعذرت: ' + String(e).slice(0, 120); } props.setProperty('yt:last', JSON.stringify({ t: riyadhTime_(new Date()), msg: 'لا شيء جديد' + cleaned })); return 'لا شيء جديد للنشر' + cleaned; }
    var titles = channelTitles_(), done = [];
    for (var i = 0; i < todo.length && done.length < PUBLISH_PER_TICK; i++) {
      var rep = reportFor_(todo[i]);
      if (!rep) continue;
      var res = publishOne_(todo[i], rep, titles);
      if (res) { done.push(res); titles[rep.title] = res.id; }
    }
    var msg = (done.length ? done.map(function (d) { return d.tag + ' ← ' + d.id + (d.skipped ? ' (موجود من قبل)' : ' (' + d.status + ')'); }).join('، ') : 'لا شيء جاهز للنشر') + cleaned;
    props.setProperty('yt:last', JSON.stringify({ t: riyadhTime_(new Date()), msg: msg, ok: true }));
    return msg;
  } catch (e) {
    PropertiesService.getScriptProperties().setProperty('yt:last', JSON.stringify({ t: riyadhTime_(new Date()), msg: String(e).slice(0, 300), ok: false }));
    throw e;
  } finally {
    lock.releaseLock();
  }
}

// ------------------------------------------------------------------ trend hunting (outlier Shorts) + reverse engineering
// Once a day: find Arabic Shorts about facts, tales and legends from the last 7 days and score each one against its own
// channel's average views per video (the "outlier" idea from youtube-niche-finder). Then Gemini watches the best ones
// and writes down why they work (analyzeViral_). Everything goes to data/trends.json (overwritten), which the engine
// reads when it writes the next idea and script. Official YouTube Data API (8 searches = 800 of the 10,000 daily units).
var TREND_QUERIES = ['هل تعلم', 'معلومات غريبة', 'حقائق مدهشة', 'عجائب الحيوانات', 'كيف يصنع', 'قصص اطفال', 'اساطير', 'قصة قصيرة'];
var TREND_FILE = 'data/trends.json';

function huntOutliers() {
  var since = new Date(Date.now() - 7 * 86400000).toISOString();
  var found = {};
  TREND_QUERIES.forEach(function (q) {
    var r = YouTube.Search.list('id', { q: q, type: 'video', videoDuration: 'short', regionCode: 'SA',
                                        relevanceLanguage: 'ar', order: 'viewCount', publishedAfter: since, maxResults: 25 });
    (r.items || []).forEach(function (it) { if (it.id && it.id.videoId && !found[it.id.videoId]) found[it.id.videoId] = q; });
  });
  var ids = Object.keys(found), vids = [];
  for (var i = 0; i < ids.length; i += 50) {
    var v = YouTube.Videos.list('snippet,statistics', { id: ids.slice(i, i + 50).join(',') });
    vids = vids.concat(v.items || []);
  }
  vids = vids.filter(function (v) { return v.snippet.channelId !== CHANNEL_ID && /[\u0600-\u06FF]/.test(v.snippet.title); });
  var chIds = Object.keys(vids.reduce(function (m, v) { m[v.snippet.channelId] = 1; return m; }, {})), avg = {};
  for (var j = 0; j < chIds.length; j += 50) {
    var c = YouTube.Channels.list('statistics', { id: chIds.slice(j, j + 50).join(',') });
    (c.items || []).forEach(function (ch) {
      var n = Number(ch.statistics.videoCount) || 0, views = Number(ch.statistics.viewCount) || 0;
      avg[ch.id] = n ? views / n : 0;
    });
  }
  var items = vids.map(function (v) {
    var views = Number(v.statistics.viewCount) || 0, base = Math.max(avg[v.snippet.channelId] || 0, 1000);
    return { id: v.id, title: v.snippet.title, views: views, score: Math.round(views / base * 10) / 10,
             channel: v.snippet.channelTitle, query: found[v.id], published: v.snippet.publishedAt.slice(0, 10) };
  }).filter(function (x) { return x.views >= 10000; });
  items.sort(function (a, b) { return b.score - a.score; });
  items = items.slice(0, 20);
  var themes = [];
  try { themes = trendThemes_(items); } catch (e) { Logger.log('themes: ' + e); }
  var old = {}, sha = null;
  try {
    var cur = gh_('/repos/' + REPO + '/contents/' + TREND_FILE);
    sha = cur.sha;
    old = JSON.parse(Utilities.newBlob(Utilities.base64Decode(cur.content.replace(/\n/g, ''))).getDataAsString('UTF-8'));
  } catch (e) { sha = sha || null; }
  var formulas = [], fnote = '';
  try { formulas = analyzeViral_(items); fnote = 'شاهد Gemini ' + formulas.length + ' مقطع ناجح'; }
  catch (e) { formulas = old.formulas || []; fnote = String(e.message || e).slice(0, 160) + ' (بقيت وصفات آخر يوم)'; }
  var body = JSON.stringify({ updated: riyadhTime_(new Date()), method: 'views / channel average views per video',
                              searched: ids.length, themes: themes, formulas: formulas, formulas_note: fnote, items: items }, null, 1);
  var put = { message: 'trends ' + riyadhDate_(new Date()), content: Utilities.base64Encode(body, Utilities.Charset.UTF_8) };
  if (sha) put.sha = sha;
  gh_('/repos/' + REPO + '/contents/' + TREND_FILE, 'put', put);
  PropertiesService.getScriptProperties().setProperty('trends:day', riyadhDate_(new Date()));
  var msg = 'بحث ' + ids.length + ' فيديو، وحفظ ' + items.length + ' ناجح و' + themes.length + ' نمط — ' + fnote +
            (items[0] ? ' — الأعلى: ' + items[0].title + ' (' + items[0].score + 'x)' : '');
  Logger.log(msg);
  return msg;
}

// Gemini watches the best outliers itself (public YouTube links passed as video parts; free tier up to 8 hours of
// YouTube video a day) and reverse-engineers each one: the opening, what the first second shows, the beats, the pacing,
// the ending and why people keep watching. The fields follow the open-source video-content-analyzer skill
// (github.com/bradautomates/head-of-content, MIT). Five videos per request keeps each call short.
var VIRAL_MODELS = ['gemini-3.8-flash', 'gemini-3.6-flash', 'gemini-flash-latest', 'gemini-3.5-flash-lite'];
var VIRAL_MAX = 10, VIRAL_BATCH = 5;

function analyzeViral_(items) {
  var top = items.filter(function (x) { return x.id; }).slice(0, VIRAL_MAX), out = [], errs = [];
  for (var b = 0; b < top.length; b += VIRAL_BATCH) {
    var batch = top.slice(b, b + VIRAL_BATCH);
    try { out = out.concat(viralBatch_(batch)); } catch (e) { errs.push(String(e.message || e).slice(0, 120)); }
  }
  if (!out.length) throw new Error('تحليل المقاطع تعذر: ' + (errs.join(' | ') || 'لا توجد مقاطع'));
  return out;
}

function viralBatch_(batch) {
  var prompt = 'هذي ' + batch.length + ' شورتس عربية نجحت هالأسبوع أكثر بكثير من متوسط قنواتها، بنفس ترتيب المقاطع المرفقة:\n' +
    batch.map(function (x, i) { return (i + 1) + ') ' + x.title + ' (' + x.score + 'x)'; }).join('\n') +
    '\n\nشاهد كل مقطع بنفسك (الصورة والصوت) وحلّل ليش نجح، عشان قناة أنيميشن سعودية عائلية بطلاها زوزو (ولد فضولي) وكيكي (بنت ذكية)' +
    ' تتعلم منه طريقة البداية والبناء بدون ما تنسخ الموضوع. لكل مقطع اكتب بالعربي البسيط:' +
    ' kind (fact للمعلومة، story للحكاية أو الأسطورة، make لكيف يُصنع)، hook (طريقة البداية بجملة عامة مثل: سؤال محيّر، حقيقة صادمة، النهاية أولاً)،' +
    ' opening_line (أول جملة تنقال أو تنكتب تقريباً)، first_second (وش يشوف المشاهد في أول ثانية بالضبط)،' +
    ' beats (من 3 إلى 6 مراحل مختصرة بالترتيب)، pacing (سرعة القطعات وطول المقطع)، ending (كيف ينتهي: سؤال، قلبة، رجعة للبداية)،' +
    ' why (ليش الناس يكملون ويعيدون)، lesson (درس واحد عملي لزوزو وكيكي).' +
    ' بدون أسماء أشخاص أو قنوات أو دول، وبدون سياسة أو دين أو أي شيء خطير. إذا ما قدرت تشاهد مقطع تجاهله.' +
    ' أعد JSON فقط: {"formulas": [{"n": رقم المقطع, "kind": "", "hook": "", "opening_line": "", "first_second": "", "beats": [""],' +
    ' "pacing": "", "ending": "", "why": "", "lesson": ""}]}';
  var parts = batch.map(function (x) { return { fileData: { fileUri: 'https://www.youtube.com/watch?v=' + x.id } }; });
  parts.push({ text: prompt });
  var key = prop_('GEMINI_KEY'), last = '';
  for (var i = 0; i < VIRAL_MODELS.length; i++) {
    var r = UrlFetchApp.fetch('https://generativelanguage.googleapis.com/v1beta/models/' + VIRAL_MODELS[i] + ':generateContent', {
      method: 'post', contentType: 'application/json', muteHttpExceptions: true, headers: { 'x-goog-api-key': key },
      payload: JSON.stringify({ contents: [{ role: 'user', parts: parts }],
                                generationConfig: { temperature: 0.3, maxOutputTokens: 8192, responseMimeType: 'application/json' } }) });
    if (r.getResponseCode() !== 200) { last = VIRAL_MODELS[i] + ' ' + r.getResponseCode() + ' ' + r.getContentText().slice(0, 120); continue; }
    try {
      var j = JSON.parse(r.getContentText());
      var text = ((((j.candidates || [])[0] || {}).content || {}).parts || []).filter(function (p) { return !p.thought; })
        .map(function (p) { return p.text || ''; }).join('');
      var f = JSON.parse(text.slice(text.indexOf('{'), text.lastIndexOf('}') + 1)).formulas || [];
      f = f.filter(function (x) { return x && x.hook && x.beats && x.beats.length; }).map(function (x) {
        var src = batch[(Number(x.n) || 0) - 1] || {};
        function c(v, n) { return String(v || '').replace(/\s+/g, ' ').trim().slice(0, n); }
        return { kind: /^(fact|story|make)$/.test(x.kind) ? x.kind : 'fact', hook: c(x.hook, 160), opening_line: c(x.opening_line, 160),
                 first_second: c(x.first_second, 240), beats: x.beats.slice(0, 6).map(function (b) { return c(b, 140); }),
                 pacing: c(x.pacing, 160), ending: c(x.ending, 160), why: c(x.why, 240), lesson: c(x.lesson, 200),
                 score: src.score || null, video: src.id || '', model: VIRAL_MODELS[i] };
      });
      if (f.length) return f;
      last = VIRAL_MODELS[i] + ' بدون نتيجة';
    } catch (e) { last = VIRAL_MODELS[i] + ' ' + String(e).slice(0, 100); }
  }
  throw new Error(last);
}

// Gemini reads the winning titles and turns them into reusable topic patterns (the YouTube Topic Insights idea:
// summarise what the top videos have in common), with names, politics and religion left out.
function trendThemes_(items) {
  if (!items.length) return [];
  var prompt = 'هذي عناوين شورتس عربية في المعلومات والحكايات والأساطير نجحت هالأسبوع أكثر من متوسط قنواتها، مع عدد المرات:\n' +
    items.map(function (x) { return '- ' + x.title + ' (' + x.score + 'x)'; }).join('\n') +
    '\n\nاستخرج من 5 إلى 8 أنماط مواضيع مشتركة تنفع قناة أنيميشن سعودية عائلية بطلاها ولد وبنت (زوزو وكيكي).' +
    ' كل نمط سطر واحد باللهجة السعودية يوصف نوع المعلومة أو الحكاية اللي تشد الناس، بدون أسماء أشخاص أو قنوات أو دول،' +
    ' وبدون سياسة أو دين أو تدخين أو نار أو أي شيء خطير. أعد JSON فقط: {"themes": ["...", "..."]}';
  var key = prop_('GEMINI_KEY'), models = ['gemini-3.5-flash-lite', 'gemini-3.5-flash', 'gemini-3.8-flash', 'gemini-flash-latest'];
  for (var i = 0; i < models.length; i++) {
    var r = UrlFetchApp.fetch('https://generativelanguage.googleapis.com/v1beta/models/' + models[i] + ':generateContent', {
      method: 'post', contentType: 'application/json', muteHttpExceptions: true, headers: { 'x-goog-api-key': key },
      payload: JSON.stringify({ contents: [{ role: 'user', parts: [{ text: prompt }] }],
                                generationConfig: { temperature: 0.4, maxOutputTokens: 1024, responseMimeType: 'application/json' } }) });
    if (r.getResponseCode() !== 200) continue;
    try {
      var j = JSON.parse(r.getContentText());
      var text = ((((j.candidates || [])[0] || {}).content || {}).parts || []).map(function (p) { return p.text || ''; }).join('');
      var t = JSON.parse(text.slice(text.indexOf('{'), text.lastIndexOf('}') + 1)).themes || [];
      t = t.map(function (x) { return String(x).trim(); }).filter(function (x) { return x.length > 8 && x.length < 200; });
      if (t.length) return t.slice(0, 8);
    } catch (e) { /* next model */ }
  }
  return [];
}

// Daily jobs, one per quiet tick (a tick that had nothing to upload), so a tick never runs past Apps Script's limit.
function dailyJobs_() {
  var props = PropertiesService.getScriptProperties(), today = riyadhDate_(new Date());
  var hour = Number(Utilities.formatDate(new Date(), 'Asia/Riyadh', 'H'));
  if (hour < 6) return '';
  if (props.getProperty('trends:day') !== today) {
    try { return ' — ترندات: ' + huntOutliers(); } catch (e) { props.setProperty('trends:day', today); return ' — صيد الترندات تعذر: ' + String(e).slice(0, 120); }
  }
  if (props.getProperty('learn:day') !== today) {
    try { return ' — تعلّم: ' + learnFromNumbers(); } catch (e) { props.setProperty('learn:day', today); return ' — التعلّم تعذر: ' + String(e).slice(0, 120); }
  }
  return '';
}

// ------------------------------------------------------------------ channel page: playlists per kind + branding
var PLAYLISTS = {
  fact: ['أسرار ومعلومات مدهشة', 'حقائق صحيحة ومدهشة عن الحيوانات والطبيعة والفضاء وجسم الإنسان والأشياء من حولنا، مع زوزو وكيكي'],
  story: ['حكايات زوزو وكيكي', 'حكايات كاملة في حلقة وحدة: حكايات عالمية، وأساطير، وحكايات عربية من جحا وكليلة ودمنة وألف ليلة وليلة، وحكايات خيالية مع زوزو وكيكي'],
  make: ['كيف يُصنع؟', 'زوزو وكيكي يتبعون رحلة الأشياء اللي نعرفها من أصلها لين توصل جاهزة'],
  occasion: ['مناسبات سعودية', 'العيد ورمضان واليوم الوطني ويوم التأسيس مع زوزو وكيكي'],
  custom: ['حلقات مختارة', 'حلقات مختارة من زوزو وكيكي']
};

function playlistFor_(kind) {
  kind = PLAYLISTS[kind] ? kind : 'fact';
  var props = PropertiesService.getScriptProperties(), id = props.getProperty('pl:' + kind);
  if (id) return id;
  var pl = YouTube.Playlists.insert({ snippet: { title: PLAYLISTS[kind][0], description: PLAYLISTS[kind][1], defaultLanguage: 'ar' },
                                      status: { privacyStatus: 'public' } }, 'snippet,status');
  props.setProperty('pl:' + kind, pl.id);
  return pl.id;
}

// Every published episode goes into the playlist of its kind once (marker <!--pl:...--> in its release).
function organizePlaylists() {
  var rels = gh_('/repos/' + REPO + '/releases?per_page=30').filter(function (r) { return /^ep-/.test(r.tag_name); });
  var added = 0;
  rels.forEach(function (r) {
    var mk = ytMark_(r);
    if (!mk || /<!--pl:/.test(r.body || '')) return;
    var zk = /<!--zk (\{.*?\})-->/.exec(r.body || ''), kind = 'fact';
    try { kind = zk ? (JSON.parse(zk[1]).kind || 'fact') : 'fact'; } catch (e) { kind = 'fact'; }
    var pid = playlistFor_(kind);
    YouTube.PlaylistItems.insert({ snippet: { playlistId: pid, resourceId: { kind: 'youtube#video', videoId: mk.id } } }, 'snippet');
    gh_('/repos/' + REPO + '/releases/' + r.id, 'patch', { body: (r.body || '') + '\n<!--pl:' + pid + '-->\n' });
    added++;
  });
  return added ? 'أضاف ' + added + ' حلقة لقوائم التشغيل' : '';
}

// One-time channel page setup: Arabic description and keywords, Saudi Arabia, Arabic language (existing branding kept).
function setupChannel() {
  var ch = YouTube.Channels.list('brandingSettings', { id: CHANNEL_ID }).items[0];
  var b = ch.brandingSettings || {};
  b.channel = b.channel || {};
  b.channel.description = 'زوزو وكيكي 🔍 أسرار وحكايات بأنيميشن سعودي!\n' +
    'كل يوم حلقات قصيرة: معلومات مدهشة وصحيحة عن الحيوانات والطبيعة والفضاء وجسم الإنسان، وحكايات وأساطير من العالم ومن تراثنا العربي، وكيف تنصنع الأشياء اللي نعرفها.\n' +
    'اشترك وفعّل الجرس عشان يوصلك كل جديد 🔔';
  b.channel.keywords = '"زوزو وكيكي" "كرتون سعودي" "انيميشن سعودي" "هل تعلم" "معلومات غريبة" "حقائق مدهشة" حكايات أساطير "قصص أطفال" "كيف يصنع"';
  b.channel.defaultLanguage = 'ar';
  b.channel.country = 'SA';
  YouTube.Channels.update({ id: CHANNEL_ID, brandingSettings: b }, 'brandingSettings');
  var back = YouTube.Channels.list('brandingSettings', { id: CHANNEL_ID }).items[0].brandingSettings.channel;
  var plId = PropertiesService.getScriptProperties().getProperty('pl:fact'), pl = '';
  if (plId) {
    YouTube.Playlists.update({ id: plId, snippet: { title: PLAYLISTS.fact[0], description: PLAYLISTS.fact[1], defaultLanguage: 'ar' } }, 'snippet');
    pl = '، وقائمة المعلومات صار اسمها: ' + PLAYLISTS.fact[0];
  }
  var msg = 'الدولة ' + back.country + '، اللغة ' + back.defaultLanguage + '، الكلمات: ' + back.keywords + pl;
  Logger.log(msg);
  return msg;
}

// ------------------------------------------------------------------ comments: first comment, replies, spam
// Official YouTube Data API only, as the channel itself. Spam lists: github.com/ThioJoe/YT-Spam-Lists (MIT).
var SPAM_FILES = ['SpamDomainsList.txt', 'SpamAccountsList.txt', 'SpamThreadsList.txt'];
var REPLIES_PER_DAY = 30, FIRST_COMMENTS_PER_TICK = 3;

function spamWords_() {
  var cache = CacheService.getScriptCache(), words = [];
  SPAM_FILES.forEach(function (f) {
    var txt = cache.get('spam:' + f);
    if (!txt) {
      var r = UrlFetchApp.fetch('https://raw.githubusercontent.com/ThioJoe/YT-Spam-Lists/main/' + f, { muteHttpExceptions: true });
      txt = r.getResponseCode() === 200 ? r.getContentText() : '';
      if (txt) cache.put('spam:' + f, txt.slice(0, 90000), 21600);
    }
    txt.split('\n').forEach(function (l) { l = l.trim().toLowerCase(); if (l && l.charAt(0) !== '#' && l.length > 3) words.push(l); });
  });
  return words;
}

function geminiShort_(prompt) {
  var key = prop_('GEMINI_KEY'), models = ['gemini-3.5-flash-lite', 'gemini-3.5-flash', 'gemini-flash-latest'];
  for (var i = 0; i < models.length; i++) {
    var r = UrlFetchApp.fetch('https://generativelanguage.googleapis.com/v1beta/models/' + models[i] + ':generateContent', {
      method: 'post', contentType: 'application/json', muteHttpExceptions: true, headers: { 'x-goog-api-key': key },
      payload: JSON.stringify({ contents: [{ role: 'user', parts: [{ text: prompt }] }],
                                generationConfig: { temperature: 0.8, maxOutputTokens: 200 } }) });
    if (r.getResponseCode() !== 200) continue;
    var j = JSON.parse(r.getContentText());
    var t = ((((j.candidates || [])[0] || {}).content || {}).parts || []).map(function (p) { return p.text || ''; }).join('').trim();
    if (t) return t;
  }
  return '';
}

function cleanReply_(t) {
  t = String(t || '').replace(/["«»]/g, '').replace(/\s+/g, ' ').trim();
  if (t === 'SKIP' || t.length < 2 || t.length > 220 || /https?:|www\.|\.com|@/i.test(t) || /[A-Za-z]{4,}/.test(t)) return '';
  if (/اشترك|لايك|subscribe/i.test(t)) return '';
  return t;
}

function engageComments() {
  var props = PropertiesService.getScriptProperties(), today = riyadhDate_(new Date()), out = [];
  if (props.getProperty('cm:day') !== today) { props.setProperty('cm:day', today); props.setProperty('cm:count', '0'); }
  var used = Number(props.getProperty('cm:count') || 0);

  // 1) first comment from the channel under each new episode: a question that invites answers
  var rels = gh_('/repos/' + REPO + '/releases?per_page=15').filter(function (r) { return /^ep-/.test(r.tag_name); });
  var posted = 0;
  rels.forEach(function (r) {
    var mk = ytMark_(r);
    if (!mk || posted >= FIRST_COMMENTS_PER_TICK || /<!--fc:/.test(r.body || '') || Date.now() - mk.t < 10 * 60000) return;
    if (Date.now() - mk.t > 3 * 86400000) return;
    var q = cleanReply_(geminiShort_('اكتب تعليق واحد قصير جداً (سطر واحد) باللهجة السعودية من قناة «زوزو وكيكي» تحت حلقتها «' + r.name +
      '»، يكون سؤال عن سر الحلقة أو حكايتها يخلي المشاهدين يجاوبون في الردود، بدون حرق الجواب، بدون روابط وبدون طلب اشتراك أو لايك، وبدون إنجليزي. اكتب التعليق فقط.')) ||
      'كنتوا تعرفون هذا السر قبل؟ 🤔 جاوبونا تحت';
    var c = YouTube.CommentThreads.insert({ snippet: { videoId: mk.id, topLevelComment: { snippet: { textOriginal: q } } } }, 'snippet');
    gh_('/repos/' + REPO + '/releases/' + r.id, 'patch', { body: (r.body || '') + '\n<!--fc:' + c.id + '-->\n' });
    posted++;
  });
  if (posted) out.push('أول تعليق تحت ' + posted + ' حلقة');

  // 2) new viewer comments: spam out, friendly short replies in
  var since = props.getProperty('cm:last') || new Date(Date.now() - 86400000).toISOString(), newest = since;
  var list = YouTube.CommentThreads.list('snippet', { allThreadsRelatedToChannelId: CHANNEL_ID, order: 'time', maxResults: 50, textFormat: 'plainText' });
  var spam = null, rejected = 0, held = 0, replied = 0;
  (list.items || []).forEach(function (th) {
    var top = th.snippet.topLevelComment, sn = top.snippet;
    if (sn.publishedAt <= since) return;
    if (sn.publishedAt > newest) newest = sn.publishedAt;
    if ((sn.authorChannelId || {}).value === CHANNEL_ID) return;
    var text = String(sn.textOriginal || sn.textDisplay || ''), low = text.toLowerCase();
    spam = spam || spamWords_();
    if (spam.some(function (w) { return low.indexOf(w) >= 0; })) {
      YouTube.Comments.setModerationStatus(top.id, 'rejected', { banAuthor: true }); rejected++; return;
    }
    if (/https?:\/\/|www\./i.test(text)) { YouTube.Comments.setModerationStatus(top.id, 'heldForReview'); held++; return; }
    if (used >= REPLIES_PER_DAY || th.snippet.totalReplyCount > 0) return;
    var reply = cleanReply_(geminiShort_('أنت قناة الأنيميشن السعودية «زوزو وكيكي». رد على تعليق المشاهد هذا برد واحد قصير جداً (أقل من 15 كلمة) ' +
      'باللهجة السعودية، لطيف وخفيف، بدون روابط وبدون طلب اشتراك أو لايك وبدون إنجليزي. إذا التعليق مسيء أو غير مفهوم أو فيه شيء غير لائق اكتب SKIP فقط.\nالتعليق: ' + text.slice(0, 500)));
    if (!reply) return;
    YouTube.Comments.insert({ snippet: { parentId: top.id, textOriginal: reply } }, 'snippet');
    used++; replied++;
  });
  props.setProperty('cm:last', newest);
  props.setProperty('cm:count', String(used));
  if (replied) out.push('رد على ' + replied + ' تعليق (اليوم ' + used + ' من ' + REPLIES_PER_DAY + ')');
  if (rejected) out.push('حذف ' + rejected + ' سبام');
  if (held) out.push('حجز ' + held + ' تعليق فيه رابط للمراجعة');
  return out.join('، ');
}

// ------------------------------------------------------------------ learning from the channel's own numbers
// First days: 2 to 5 days after publishing (YouTube Analytics lags 1-3 days), the share of viewers who stayed past the
// opening in the episode's first two days is read once and stored in its release (<!--d1 {...}-->), so the channel
// learns from new episodes before their first week ends. Checked at most every 6 hours per episode.
function firstDayNumbers() {
  var props = PropertiesService.getScriptProperties();
  var rels = gh_('/repos/' + REPO + '/releases?per_page=30').filter(function (r) { return /^ep-/.test(r.tag_name); });
  var now = Date.now(), done = 0;
  rels.forEach(function (r) {
    var mk = ytMark_(r), age = mk ? now - mk.t : 0;
    if (!mk || /<!--d1 /.test(r.body || '') || age < 2 * 86400000 || age > 5 * 86400000) return;
    if (now - Number(props.getProperty('d1x:' + mk.id) || 0) < 6 * 3600000) return;
    props.setProperty('d1x:' + mk.id, String(now));
    var rep = YouTubeAnalytics.Reports.query({ ids: 'channel==MINE', startDate: riyadhDate_(new Date(mk.t)),
      endDate: riyadhDate_(new Date(mk.t + 86400000)), dimensions: 'video', filters: 'video==' + mk.id,
      metrics: 'engagedViews,views,likes,comments' });
    var row = (rep.rows || [])[0];
    if (!row) return;                                   // no Analytics data yet: look again later
    var zk = /<!--zk (\{.*?\})-->/.exec(r.body || ''), kind = '';
    try { kind = zk ? (JSON.parse(zk[1]).kind || '') : ''; } catch (e) { kind = ''; }
    var m = { kind: kind, days: 2 };
    (rep.columnHeaders || []).forEach(function (h, i) { if (h.name !== 'video') m[h.name] = row[i]; });
    m.reward = stayedReward_(m);
    gh_('/repos/' + REPO + '/releases/' + r.id, 'patch', { body: (r.body || '') + '\n<!--d1 ' + JSON.stringify(m) + '-->\n' });
    props.deleteProperty('d1x:' + mk.id);
    done++;
  });
  return done ? 'قرأ أرقام أول يومين لـ ' + done + ' حلقة' : '';
}

// Eight days after an episode is published (YouTube Analytics lags 2-3 days) its first-week numbers are read once and
// stored in its release (<!--perf {...}-->). Kinds that keep beating the channel average get a bigger share of the next
// episodes, within limits, through data/weights.json which the engine reads (the youtube-automation-agent learning idea).
var BASE_WEIGHTS = { fact: 40, story: 40, make: 20 };
// Opening experiment: the engine opens each episode one of four ways; the same stayed share decides which wins.
var BASE_HOOKS = { result: 25, shock: 25, question: 25, challenge: 25 };
var MIN_VIEWS = 20;  // fewer views than this say nothing about the opening, so the episode is not scored

// Share of viewers who stayed past the opening: engaged views / views (since March 2025 a Shorts view counts every
// start or replay, engaged views keep the old count), the API's closest number to Studio's "viewed vs swiped away".
function stayedReward_(m) {
  var v = Number(m.views || 0), e = Number(m.engagedViews || 0);
  return (v >= MIN_VIEWS && e >= 0) ? Math.round(Math.min(e / v, 1) * 1000) / 1000 : null;
}
var WEIGHTS_FILE = 'data/weights.json';

function learnFromNumbers() {
  var rels = gh_('/repos/' + REPO + '/releases?per_page=100').filter(function (r) { return /^ep-/.test(r.tag_name); });
  var now = Date.now(), todo = [], scored = [], early = [];
  rels.forEach(function (r) {
    var mk = ytMark_(r);
    if (!mk) return;
    var zk = /<!--zk (\{.*?\})-->/.exec(r.body || ''), kind = '', hook = '';
    try { var info = zk ? JSON.parse(zk[1]) : {}; kind = info.kind || ''; hook = info.hook || ''; } catch (e) { kind = ''; hook = ''; }
    var perf = /<!--perf (\{.*?\})-->/.exec(r.body || '');
    if (perf) { try { var p = JSON.parse(perf[1]); if (typeof p.reward === 'number' && p.source === 'analytics-stayed') scored.push({ kind: p.kind || kind, hook: hook, reward: p.reward }); } catch (e) {} return; }
    if (now - mk.t >= 8 * 86400000) { todo.push({ rel: r, id: mk.id, t: mk.t, kind: kind, hook: hook }); return; }
    var d1 = /<!--d1 (\{.*?\})-->/.exec(r.body || '');
    if (d1) { try { var q = JSON.parse(d1[1]); if (typeof q.reward === 'number') early.push({ kind: q.kind || kind, hook: hook, reward: q.reward }); } catch (e) {} }
  });
  var fresh = 0;
  todo.slice(0, 15).forEach(function (x) {
    var m = {};
    try {
      var rep = YouTubeAnalytics.Reports.query({ ids: 'channel==MINE', startDate: riyadhDate_(new Date(x.t)),
        endDate: riyadhDate_(new Date(x.t + 6 * 86400000)), dimensions: 'video', filters: 'video==' + x.id,
        metrics: 'engagedViews,views,averageViewPercentage,likes,comments,subscribersGained' });
      var row = (rep.rows || [])[0];
      if (row) (rep.columnHeaders || []).forEach(function (h, i) { if (h.name !== 'video') m[h.name] = row[i]; });
    } catch (e) { m.error = String(e).slice(0, 80); }
    if (m.views === undefined && now - x.t < 30 * 86400000) return;   // no Analytics data yet: try again tomorrow
    m.kind = x.kind;
    m.source = 'analytics-stayed';
    m.reward = stayedReward_(m);                                       // null when too few views to say anything
    gh_('/repos/' + REPO + '/releases/' + x.rel.id, 'patch', { body: (x.rel.body || '') + '\n<!--perf ' + JSON.stringify(m) + '-->\n' });
    if (typeof m.reward === 'number') scored.push({ kind: x.kind, hook: x.hook, reward: m.reward });
    fresh++;
  });
  // Week numbers and first-day numbers are on different scales, so each episode is compared with the mean of its own
  // group before the kinds are compared (the episode counts once, with its week numbers when it has them).
  var rel = relative_(scored.slice(0, 60)).concat(relative_(early));
  var w = computeWeights_(rel, BASE_WEIGHTS, 'kind');
  var hw = computeWeights_(rel, BASE_HOOKS, 'hook');
  var body = JSON.stringify({ updated: riyadhTime_(new Date()), scored: scored.length, first_day: early.length, means: w.means,
                              counts: w.counts, weights: w.weights, hooks: hw.weights, hook_means: hw.means, hook_counts: hw.counts,
                              rule: 'share of viewers who stayed past the opening (engaged views / views, at least ' + MIN_VIEWS + ' views), first week and first two days each relative to its group; kind mean / channel mean, limited to x0.5..x2, minimum 8% each' }, null, 1);
  var sha = null;
  try { sha = gh_('/repos/' + REPO + '/contents/' + WEIGHTS_FILE).sha; } catch (e) { sha = null; }
  var put = { message: 'weights ' + riyadhDate_(new Date()), content: Utilities.base64Encode(body, Utilities.Charset.UTF_8) };
  if (sha) put.sha = sha;
  gh_('/repos/' + REPO + '/contents/' + WEIGHTS_FILE, 'put', put);
  PropertiesService.getScriptProperties().setProperty('learn:day', riyadhDate_(new Date()));
  var msg = 'قاس ' + fresh + ' حلقة جديدة، والمجموع ' + scored.length + ' بأرقام أسبوع و' + early.length + ' بأرقام أول يوم — النسب: ' +
    Object.keys(w.weights).map(function (k) { return k + ' ' + w.weights[k] + '%'; }).join('، ') + ' — البدايات: ' +
    Object.keys(hw.weights).map(function (k) { return k + ' ' + hw.weights[k] + '%'; }).join('، ');
  Logger.log(msg);
  return msg;
}

function relative_(list) {
  var sum = 0;
  list.forEach(function (s) { sum += s.reward; });
  var mean = list.length ? sum / list.length : 0;
  return list.map(function (s) { return { kind: s.kind, hook: s.hook, reward: mean > 0 ? s.reward / mean : 1 }; });
}

function computeWeights_(scored, base, key) {
  var sums = {}, counts = {}, all = 0, n = 0;
  scored.forEach(function (s) {
    var k = s[key];
    if (!(k in base)) return;
    sums[k] = (sums[k] || 0) + s.reward; counts[k] = (counts[k] || 0) + 1; all += s.reward; n++;
  });
  var mean = n ? all / n : 0, means = {}, raw = {}, total = 0;
  Object.keys(base).forEach(function (k) {
    means[k] = counts[k] ? Math.round(sums[k] / counts[k] * 1000) / 1000 : null;
    var f = (counts[k] >= 3 && mean > 0) ? Math.min(2, Math.max(0.5, means[k] / mean)) : 1;
    raw[k] = base[k] * f; total += raw[k];
  });
  var weights = {};
  Object.keys(raw).forEach(function (k) { weights[k] = Math.max(8, Math.round(raw[k] / total * 100)); });
  return { weights: weights, means: means, counts: counts };
}

// Two days after an episode reaches YouTube its video file is deleted from GitHub; the release keeps the title,
// description, report.json and the one-line idea the engine reads to avoid repeats. Old script properties are pruned.
var KEEP_VIDEO_HOURS = 48;
function cleanupVideos_(rels) {
  var props = PropertiesService.getScriptProperties(), removed = 0;
  try {
    rels.forEach(function (r) {
      var mark = ytMark_(r), id = props.getProperty('yt:' + r.tag_name);
      if (!mark && id) {                                   // episodes published before the marker existed
        var pub = JSON.parse(props.getProperty('pub:' + r.tag_name) || '{}');
        var t = pub.youtube ? new Date(pub.youtube.replace(' ', 'T') + ':00+03:00').getTime() : Date.now();
        markRelease_(r, id, t);
        mark = ytMark_(r);
      }
      if (!mark || Date.now() - mark.t < KEEP_VIDEO_HOURS * 3600000) return;
      var mp4 = (r.assets || []).filter(function (a) { return a.name === 'short.mp4'; })[0];
      if (mp4) { gh_('/repos/' + REPO + '/releases/assets/' + mp4.id, 'delete'); removed++; }
    });
    var keep = {};
    rels.forEach(function (r) { keep[r.tag_name] = true; });
    var all = props.getProperties();
    Object.keys(all).forEach(function (k) {
      var m = /^(yt|pub):(ep-.+)$/.exec(k);
      if (m && !keep[m[2]]) props.deleteProperty(k);
    });
  } catch (e) {
    return ' — تنظيف الفيديوهات تعذر: ' + String(e).slice(0, 120);
  }
  return removed ? ' — حُذف ملف ' + removed + ' فيديو من GitHub بعد يومين من نشره' : '';
}

function setupAutoPublish() {
  guard_();
  if (currentEmail_() !== CHANNEL_OWNER) throw new Error('فعّل النشر من حساب القناة ' + CHANNEL_OWNER);
  ScriptApp.getProjectTriggers().forEach(function (t) { if (t.getHandlerFunction() === 'autoPublish') ScriptApp.deleteTrigger(t); });
  ScriptApp.newTrigger('autoPublish').timeBased().everyMinutes(10).create();
  return autoPublish();
}

function publishNow() {
  guard_();
  if (currentEmail_() !== CHANNEL_OWNER) throw new Error('النشر يشتغل من حساب القناة ' + CHANNEL_OWNER);
  return autoPublish();
}

function publishState_() {
  var props = PropertiesService.getScriptProperties();
  var on = false;
  try { on = ScriptApp.getProjectTriggers().some(function (t) { return t.getHandlerFunction() === 'autoPublish'; }); } catch (e) { on = !!props.getProperty('yt:last'); }
  return { on: on, last: JSON.parse(props.getProperty('yt:last') || 'null') };
}
