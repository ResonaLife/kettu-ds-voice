import assert from 'node:assert/strict'
import path from 'node:path'
import test from 'node:test'
import { loadPlugin } from '@kettuai/plugin-api/testing'

const PLUGIN_DIR = path.resolve(import.meta.dirname, '..')

const makeSession = (id = 'sess_1') => ({
  id,
  title: 'Voice test session',
  project: '/project',
  agent: 'claude',
  state: 'ready',
  doing: null,
  parentId: null,
  createdAt: 0,
  updatedAt: 0,
  archived: false,
})

function makePcmFrameBase64(amplitude, durationMs = 200) {
  const sampleCount = Math.floor((16000 * durationMs) / 1000)
  const buf = Buffer.alloc(sampleCount * 2)
  for (let i = 0; i < sampleCount; i++) {
    const val = i % 2 === 0 ? amplitude : -amplitude
    buf.writeInt16LE(val, i * 2)
  }
  return buf.toString('base64')
}

function makeMacProcessRun(extraDevices = '[0] BlackHole 2ch\n[1] 外置麦克风\n') {
  return (prog) => {
    if (prog.command === 'uname') return { exitCode: 0, stdout: 'Darwin\n' }
    if (prog.command === '/usr/bin/swift') return { exitCode: 0, stdout: 'AUTHORIZED\n' }
    if (prog.command.includes('ffmpeg') && prog.args?.includes('-list_devices')) {
      return {
        exitCode: 1,
        stderr: `[AVFoundation indev] AVFoundation audio devices:\n${extraDevices}`,
      }
    }
    if (prog.command.includes('ffmpeg') || prog.command.includes('python3')) {
      return { exitCode: 0, stdout: 'version 1.0\n' }
    }
    return { exitCode: 0, stdout: '' }
  }
}

async function flushMicrotasks() {
  for (let i = 0; i < 8; i++) {
    await new Promise((resolve) => setImmediate(resolve))
  }
}

test('pure helpers: base64 round-trip, WAV header, RMS, joinSegments', () => {
  const plugin = loadPlugin(PLUGIN_DIR, { secrets: { deepseekApiKey: 'sk-test' } })
  const h = plugin.exports._test

  const sample = new Uint8Array([0, 1, 2, 127, 128, 254, 255])
  const encoded = h.encodeBase64(sample)
  assert.equal(encoded, Buffer.from(sample).toString('base64'))
  assert.deepEqual([...h.decodeBase64(encoded)], [...sample])

  const pcm = new Uint8Array([0x10, 0x00, 0xf0, 0xff])
  const wav = h.buildWavBytes([pcm], pcm.length, 16000)
  assert.equal(wav.length, 48)
  assert.equal(Buffer.from(wav.subarray(0, 4)).toString('ascii'), 'RIFF')
  assert.equal(Buffer.from(wav.subarray(8, 12)).toString('ascii'), 'WAVE')
  assert.equal(Buffer.from(wav.subarray(36, 40)).toString('ascii'), 'data')
  assert.equal(new DataView(wav.buffer).getUint16(20, true), 1)
  assert.equal(new DataView(wav.buffer).getUint16(22, true), 1)
  assert.equal(new DataView(wav.buffer).getUint32(24, true), 16000)
  assert.equal(new DataView(wav.buffer).getUint16(34, true), 16)

  assert.equal(Math.round(h.computePcmRms(Buffer.from(makePcmFrameBase64(1200), 'base64'))), 1200)
  assert.equal(h.computePcmRms(Buffer.from(makePcmFrameBase64(0), 'base64')), 0)
  assert.equal(h.rmsToWave(0).bar, '▁')
  assert.equal(h.rmsToWave(5000).bar, '█')
  assert.ok(h.rmsToWave(1500).pct > 50)
  assert.equal(h.joinSegments(['你好，', '世界']), '你好，世界')
  assert.equal(h.joinSegments(['Hello', 'world']), 'Hello world')
  assert.equal(h.formatClock(65000), '01:05')
})

test('composer mode: click mic to start (no spinner lock), live text shows in statusbar per segment, click SAME mic to stop & insert into input box', async () => {
  let reqCount = 0
  const plugin = loadPlugin(PLUGIN_DIR, {
    locale: 'zh-CN',
    secrets: { deepseekApiKey: 'sk-composer-mode' },
    settings: { submitMode: 'composer', silenceSplit: false, segmentSeconds: 30 },
    sessions: [makeSession('sess_composer')],
    processRun: makeMacProcessRun(),
    fetch: (req) => {
      reqCount++
      assert.equal(req.url, 'https://api.deepseek.com/v1/tools/asr')
      assert.equal(req.headers.authorization, 'Bearer sk-composer-mode')
      const rawBuf = Buffer.isBuffer(req.body) ? req.body : Buffer.from(String(req.raw ?? ''), 'utf8')
      assert.ok(rawBuf.includes(Buffer.from('RIFF')))
      assert.ok(rawBuf.includes(Buffer.from('WAVE')))
      return {
        status: 200,
        body: {
          request_id: `c_${reqCount}`,
          text: reqCount === 1 ? '帮我把这个文字' : '直接放进输入框里。',
          duration_ms: 800,
        },
      }
    },
  })

  // Click 1 on composer mic returns immediately (so mic button stays clickable, no spinner lock)
  const startRes = await plugin.hook('slot.run', {
    slot: 'composer.action',
    id: 'voice-insert',
    locale: 'zh-CN',
    text: '',
    session: makeSession('sess_composer'),
  })
  assert.equal(startRes, undefined)
  assert.equal(plugin.programs.length, 1)

  const recorder = plugin.programs[0]
  const speech = makePcmFrameBase64(1800, 200)
  await recorder.output(`PCM:${speech}\nPCM:${speech}\nPCM:${speech}\nPCM:${speech}\n`)
  assert.equal(plugin.items.get('voice-toggle')?.tone, 'danger')
  const liveWave = plugin.items.get('voice-toggle')
  assert.match(liveWave?.text ?? '', /[▂▃▄▅▆▇█]/)
  assert.ok((liveWave?.progress ?? 0) > 40)
  await plugin.hook('slot.run', {
    slot: 'statusbar.item',
    id: 'voice-segment',
    locale: 'zh-CN',
    session: makeSession('sess_composer'),
  })
  await flushMicrotasks()

  // Live recognized text is directly visible on statusbar (no hovering needed!)
  const livePreview = plugin.items.get('voice-segment')
  assert.equal(livePreview?.tone, 'success')
  assert.match(livePreview?.text ?? '', /帮我把这个文字/)

  // Persistent live-transcript side panel was auto-opened and renders the full multi-line transcript
  assert.ok(plugin.opened.some((o) => o.kind === 'view' && o.view === 'live-transcript'))
  const panel = await plugin.hook('view.data', { view: 'live-transcript', params: {}, locale: 'zh-CN' })
  assert.ok(panel.blocks.some((b) => b.type === 'text' && b.text.includes('帮我把这个文字')))

  // Segment 2 spoken, then user clicks SAME composer mic button to stop & insert directly!
  await recorder.output(`PCM:${speech}\nPCM:${speech}\nPCM:${speech}\nPCM:${speech}\n`)
  const stopPromise = plugin.hook('slot.run', {
    slot: 'composer.action',
    id: 'voice-insert',
    locale: 'zh-CN',
    text: '',
    session: makeSession('sess_composer'),
  })
  await flushMicrotasks()
  await recorder.exit(0)
  const micResult = await stopPromise

  assert.deepEqual(micResult, { insert: '帮我把这个文字直接放进输入框里。' })
  assert.equal(plugin.sessionActions.length, 0)
})

test('default composer mode: stopping from statusbar buffers transcript for one-click mic insert', async () => {
  const plugin = loadPlugin(PLUGIN_DIR, {
    locale: 'zh-CN',
    secrets: { deepseekApiKey: 'sk-bar-stop' },
    settings: { submitMode: 'composer', silenceSplit: false },
    sessions: [makeSession('sess_bar')],
    processRun: makeMacProcessRun(),
    fetch: () => ({
      status: 200,
      body: { request_id: 'b_1', text: '先放进输入框让我检查一下', duration_ms: 800 },
    }),
  })

  await plugin.hook('slot.run', {
    slot: 'statusbar.item',
    id: 'voice-toggle',
    locale: 'zh-CN',
    session: makeSession('sess_bar'),
  })
  const recorder = plugin.programs[0]
  await recorder.output('READY:ffmpeg\nACTIVE:1\n')
  const speech = makePcmFrameBase64(1800, 200)
  await recorder.output(`PCM:${speech}\nPCM:${speech}\nPCM:${speech}\nPCM:${speech}\n`)

  // Stop via statusbar button
  await plugin.hook('slot.run', {
    slot: 'statusbar.item',
    id: 'voice-toggle',
    locale: 'zh-CN',
    session: makeSession('sess_bar'),
  })
  await recorder.exit(0)
  await flushMicrotasks()

  // Never auto-sent; statusbar turns green prompting one click on mic to insert
  assert.equal(plugin.sessionActions.length, 0)
  assert.equal(plugin.items.get('voice-toggle')?.tone, 'success')

  // Clicking composer mic immediately inserts buffered text
  const insertRes = await plugin.hook('slot.run', {
    slot: 'composer.action',
    id: 'voice-insert',
    locale: 'zh-CN',
    text: '',
    session: makeSession('sess_bar'),
  })
  assert.deepEqual(insertRes, { insert: '先放进输入框让我检查一下' })
})

test('optional "segment" mode auto-splits on pause (VAD) and sends to session in strict order', async () => {
  const sentMessages = []
  let resolveFirst
  let callIndex = 0

  const plugin = loadPlugin(PLUGIN_DIR, {
    locale: 'en',
    secrets: { deepseekApiKey: 'sk-vad-test' },
    settings: {
      submitMode: 'segment',
      silenceSplit: true,
      silenceSeconds: 1,
      silenceThreshold: 400,
    },
    sessions: [makeSession('sess_vad')],
    processRun: makeMacProcessRun(),
    sessionsSend: (opts) => {
      sentMessages.push(opts.text)
      return { id: opts.id, delivered: 'sent' }
    },
    fetch: () => {
      callIndex++
      if (callIndex === 1) {
        return new Promise((resolve) => {
          resolveFirst = () =>
            resolve({ status: 200, body: { request_id: 'r1', text: 'First sentence.', duration_ms: 1400 } })
        })
      }
      return { status: 200, body: { request_id: 'r2', text: 'Second sentence.', duration_ms: 1400 } }
    },
  })

  await plugin.hook('slot.run', {
    slot: 'statusbar.item',
    id: 'voice-toggle',
    locale: 'en',
    session: makeSession('sess_vad'),
  })
  const recorder = plugin.programs[0]
  const speech = makePcmFrameBase64(2000, 200)
  const silence = makePcmFrameBase64(20, 200)

  await recorder.output(
    `PCM:${speech}\nPCM:${speech}\nPCM:${speech}\n` +
      `PCM:${silence}\nPCM:${silence}\nPCM:${silence}\nPCM:${silence}\nPCM:${silence}\n`,
  )
  await recorder.output(
    `PCM:${speech}\nPCM:${speech}\nPCM:${speech}\n` +
      `PCM:${silence}\nPCM:${silence}\nPCM:${silence}\nPCM:${silence}\nPCM:${silence}\n`,
  )
  await flushMicrotasks()

  assert.deepEqual(sentMessages, [])

  resolveFirst()
  await flushMicrotasks()
  assert.deepEqual(sentMessages, ['First sentence.', 'Second sentence.'])

  await recorder.exit(0)
})

test('missing API key shows warning style on statusbar and never opens any view', async () => {
  const plugin = loadPlugin(PLUGIN_DIR, {
    locale: 'zh-CN',
    sessions: [makeSession()],
  })

  const item = await plugin.hook('slot.item', {
    slot: 'statusbar.item',
    id: 'voice-toggle',
    locale: 'zh-CN',
  })
  assert.equal(item.tone, 'warning')

  const runResult = await plugin.hook('slot.run', {
    slot: 'composer.action',
    id: 'voice-insert',
    locale: 'zh-CN',
    text: '',
    session: makeSession(),
  })
  assert.match(runResult.error, /DeepSeek API Key/)
  assert.equal(runResult.open, undefined)
  assert.equal(plugin.programs.length, 0)
})

test('surfaces macOS microphone permission denial cleanly and logs error', async () => {
  const plugin = loadPlugin(PLUGIN_DIR, {
    locale: 'zh-CN',
    secrets: { deepseekApiKey: 'sk-perm-test' },
    sessions: [makeSession('sess_perm')],
    processRun: (prog) => {
      if (prog.command === 'uname') return { exitCode: 0, stdout: 'Darwin\n' }
      if (prog.command === '/usr/bin/swift') return { exitCode: 0, stdout: 'DENIED\n' }
      return { exitCode: 0, stdout: '' }
    },
  })

  const res = await plugin.hook('slot.run', {
    slot: 'composer.action',
    id: 'voice-insert',
    locale: 'zh-CN',
    text: '',
    session: makeSession('sess_perm'),
  })
  assert.match(res.error, /麦克风权限/)
  assert.ok(plugin.logs.some((log) => log.level === 'error'))
})

test('when polishWithDeepSeek is enabled, calls deepseek-chat with same API key and falls back safely on error', async () => {
  let failPolish = false
  const plugin = loadPlugin(PLUGIN_DIR, {
    locale: 'zh-CN',
    secrets: { deepseekApiKey: 'sk-shared-key' },
    settings: { submitMode: 'composer', polishWithDeepSeek: true, silenceSplit: false },
    sessions: [makeSession('sess_polish')],
    processRun: makeMacProcessRun(),
    fetch: (req) => {
      assert.equal(req.headers.authorization, 'Bearer sk-shared-key')
      if (req.url === 'https://api.deepseek.com/v1/tools/asr') {
        return {
          status: 200,
          body: { request_id: 'asr_p1', text: '呃，帮我。检查一下这个，这个代码的问题。', duration_ms: 900 },
        }
      }
      if (req.url === 'https://api.deepseek.com/chat/completions') {
        assert.equal(req.body.model, 'deepseek-chat')
        if (failPolish) return { status: 503, body: { error: { message: 'busy' } } }
        return {
          status: 200,
          body: { choices: [{ message: { content: '帮我检查一下这段代码的问题。' } }] },
        }
      }
      throw new Error(`Unexpected URL: ${req.url}`)
    },
  })

  // Case 1: Polish succeeds
  await plugin.hook('slot.run', {
    slot: 'composer.action',
    id: 'voice-insert',
    locale: 'zh-CN',
    text: '',
    session: makeSession('sess_polish'),
  })
  const rec1 = plugin.programs[0]
  const speech = makePcmFrameBase64(1800, 200)
  await rec1.output(`READY:ffmpeg\nACTIVE:1\nPCM:${speech}\nPCM:${speech}\nPCM:${speech}\nPCM:${speech}\n`)
  const stop1 = plugin.hook('slot.run', {
    slot: 'composer.action',
    id: 'voice-insert',
    locale: 'zh-CN',
    text: '',
    session: makeSession('sess_polish'),
  })
  await flushMicrotasks()
  await rec1.exit(0)
  assert.deepEqual(await stop1, { insert: '帮我检查一下这段代码的问题。' })

  // Case 2: Polish fails -> falls back to raw transcript without losing speech
  failPolish = true
  await plugin.hook('slot.run', {
    slot: 'composer.action',
    id: 'voice-insert',
    locale: 'zh-CN',
    text: '',
    session: makeSession('sess_polish'),
  })
  const rec2 = plugin.programs[1]
  await rec2.output(`READY:ffmpeg\nACTIVE:1\nPCM:${speech}\nPCM:${speech}\nPCM:${speech}\nPCM:${speech}\n`)
  const stop2 = plugin.hook('slot.run', {
    slot: 'composer.action',
    id: 'voice-insert',
    locale: 'zh-CN',
    text: '',
    session: makeSession('sess_polish'),
  })
  await flushMicrotasks()
  await rec2.exit(0)
  assert.deepEqual(await stop2, { insert: '呃，帮我。检查一下这个，这个代码的问题。' })
  assert.ok(plugin.toasts.some((t) => t.tone === 'warning' && /保留原始转写文本/.test(t.text)))
})

test('microphone selector view enumerates local devices, saves dropdown choice, and passes it to recorder', async () => {
  const plugin = loadPlugin(PLUGIN_DIR, {
    locale: 'zh-CN',
    secrets: { deepseekApiKey: 'sk-mic-picker' },
    sessions: [makeSession('sess_mp')],
    processRun: makeMacProcessRun(),
  })

  const page = await plugin.hook('view.data', { view: 'mic-picker', params: {}, locale: 'zh-CN' })
  const form = page.blocks.find((b) => b.type === 'form')
  assert.ok(form)
  const choice = form.fields.find((f) => f.key === 'device' && f.type === 'choice')
  assert.ok(choice)
  assert.equal(choice.options.length, 3)
  assert.equal(choice.options[0].value, '__default__')
  assert.equal(choice.options[2].value, ':1')

  const saveRes = await plugin.hook('view.action', {
    view: 'mic-picker',
    action: 'save-mic',
    values: { device: ':1' },
    params: {},
    locale: 'zh-CN',
  })
  assert.match(saveRes.notice, /:1/)

  // Next recording passes the chosen device ":1" to ffmpeg command
  await plugin.hook('slot.run', {
    slot: 'composer.action',
    id: 'voice-insert',
    locale: 'zh-CN',
    text: '',
    session: makeSession('sess_mp'),
  })
  assert.equal(plugin.programs.length, 1)
  assert.ok(plugin.programs[0].options.command.includes("':1'"))
})

test('when no local recorder is installed, shows one-click Agent install button and opens ui.compose prefilled session', async () => {
  const plugin = loadPlugin(PLUGIN_DIR, {
    locale: 'zh-CN',
    secrets: { deepseekApiKey: 'sk-missing-rec' },
    sessions: [makeSession('sess_norec')],
    processRun: (prog) => {
      if (prog.command === 'uname') return { exitCode: 0, stdout: 'Darwin\n' }
      if (prog.command === '/usr/bin/swift') return { exitCode: 0, stdout: 'AUTHORIZED\n' }
      throw new Error('ENOENT')
    },
  })

  // Plugin page shows a warning notice with the one-click "Ask agent to install recorder" button
  const page = await plugin.hook('view.data', { view: 'mic-picker', params: {}, locale: 'zh-CN' })
  const notice = page.blocks.find((b) => b.type === 'notice' && b.tone === 'warning')
  assert.ok(notice)
  assert.ok(notice.actions.some((a) => a.id === 'install-recorder'))

  // Clicking the button calls ui.compose with an OS-specific install prompt (never auto-sends)
  await plugin.hook('view.action', {
    view: 'mic-picker',
    action: 'install-recorder',
    params: {},
    locale: 'zh-CN',
  })
  const composed = plugin.opened.find((o) => o.kind === 'compose')
  assert.ok(composed)
  assert.equal(composed.project, null)
  assert.match(composed.text, /brew install ffmpeg/)
})
