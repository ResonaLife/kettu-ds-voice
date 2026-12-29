// @ts-check
/// <reference types="@kettuai/plugin-api" />

// DeepSeek Voice Input — segmented voice input for Kettu powered by DeepSeek Speech-to-Text
// (POST https://api.deepseek.com/v1/tools/asr) with a dedicated API key.
// Default mode ("composer"): records continuously with automatic/manual segmented ASR uploads,
// and inserts the transcribed text directly into the composer input box without sending.

const DEEPSEEK_ASR_URL = 'https://api.deepseek.com/v1/tools/asr'
const DEEPSEEK_CHAT_URL = 'https://api.deepseek.com/chat/completions'
const DEEPSEEK_POLISH_MODEL = 'deepseek-chat'
const DEFAULT_POLISH_SYSTEM_PROMPT =
  'You clean up raw segmented voice-to-text transcripts into a clear, natural prompt for an AI assistant. ' +
  'Remove filler words (e.g., 呃, 嗯, 那个, uh, um), stuttering/repeated phrases, and awkward mid-sentence punctuation caused by audio segmentation. ' +
  'Keep the speaker’s exact meaning, intent, technical terms, and original language without adding new requirements. ' +
  'Output ONLY the cleaned prompt text with no quotes, markdown fences, or explanation.'
const SAMPLE_RATE = 16000
const CHANNELS = 1
const BITS_PER_SAMPLE = 16
const BYTES_PER_SECOND = SAMPLE_RATE * CHANNELS * (BITS_PER_SAMPLE / 8) // 32,000 B/s
const MAX_DEEPSEEK_AUDIO_BYTES = 8 * 1024 * 1024 // 8 MiB DeepSeek hard limit
const MAX_SEGMENT_SECONDS_LIMIT = 110 // safely under DeepSeek's 120s hard limit
const MAX_COMPOSER_HOLD_MS = 98000 // leave 17s safety margin under Kettu's 115s slot.run limit
const MIN_AUTO_SEGMENT_MS = 600 // ignore tiny accidental silence/click bursts
const UPLOAD_CHUNK_BYTES = 245760 // 240 KiB per network.write (< 512 KiB limit, divisible by 3)
const STORAGE_SELECTED_DEVICE_KEY = 'selected_mic_device_v1'
const DEFAULT_MIC_OPTION_VALUE = '__default__'

// macOS AVFoundation microphone permission helper (runs via /usr/bin/swift once until authorized).
const SWIFT_MIC_AUTH_SCRIPT = [
  'import AVFoundation',
  'import Foundation',
  'let s = AVCaptureDevice.authorizationStatus(for: .audio)',
  'if s == .authorized { print("AUTHORIZED") }',
  'else if s == .notDetermined {',
  '  let sem = DispatchSemaphore(value: 0)',
  '  var granted = false',
  '  AVCaptureDevice.requestAccess(for: .audio) { ok in granted = ok; sem.signal() }',
  '  _ = sem.wait(timeout: .now() + 25)',
  '  print(granted ? "AUTHORIZED" : "DENIED")',
  '} else { print("DENIED") }',
].join('\n')

// Tiny unbuffered stdin-to-base64 PCM framer (200 ms = 6,400 bytes per line) for macOS & Linux.
const PYTHON_PCM_FRAMER = [
  'import sys, base64',
  'r = sys.stdin.buffer',
  'while True:',
  ' d = r.read(6400)',
  ' if not d: break',
  ' d = d[:len(d) - (len(d) % 2)]',
  ' if d:',
  '  sys.stdout.write("PCM:" + base64.b64encode(d).decode("ascii") + "\\n")',
  '  sys.stdout.flush()',
].join('\n')

// Equivalent unbuffered stdin-to-base64 PCM framer for Windows PowerShell.
const POWERSHELL_PCM_FRAMER =
  '$in=[Console]::OpenStandardInput();' +
  '$buf=New-Object byte[] 6400;' +
  'while(($n=$in.Read($buf,0,6400)) -gt 0){' +
  '$e=$n-($n%2);' +
  'if($e -gt 0){[Console]::Out.WriteLine("PCM:"+[Convert]::ToBase64String($buf,0,$e));[Console]::Out.Flush()}' +
  '}'

/**
 * Safely quote one argument for /bin/sh (POSIX single-quoting).
 * @param {string} arg
 * @returns {string}
 */
function quotePosix(arg) {
  return `'${String(arg).replace(/'/g, "'\\''")}'`
}

/**
 * Safely quote one argument for Windows cmd.exe.
 * @param {string} arg
 * @returns {string}
 */
function quoteWin(arg) {
  return `"${String(arg).replace(/"/g, '\\"')}"`
}

/**
 * @typedef {'composer' | 'segment' | 'stop'} SubmitMode
 * @typedef {'transcribing' | 'ready' | 'submitted' | 'empty' | 'failed'} SegmentStatus
 *
 * @typedef {object} VoiceSegment
 * @property {number} runId
 * @property {number} seq
 * @property {string | null} sessionId
 * @property {number} durationMs
 * @property {SegmentStatus} status
 * @property {string} text
 * @property {string} [error]
 *
 * @typedef {object} RecordingRun
 * @property {number} runId
 * @property {string} procId
 * @property {string | null} sessionId
 * @property {string} locale
 * @property {string} backend
 * @property {boolean} audioActive
 * @property {number} startedAt
 * @property {number} nextSeq
 * @property {Uint8Array[]} chunks
 * @property {number} pcmBytes
 * @property {boolean} speechDetected
 * @property {boolean} anySpeechInRun
 * @property {number} silenceMs
 * @property {number} runSilenceMs
 * @property {boolean} holdForComposer
 * @property {number} autoFinishSeconds
 * @property {number | null} maxHoldTimer
 * @property {number | null} noAudioTimer
 * @property {boolean} stopping
 * @property {boolean} stopped
 * @property {string} stdoutBuf
 * @property {string[]} stderrLines
 * @property {SubmitMode} submitMode
 * @property {number} segmentSeconds
 * @property {boolean} silenceSplit
 * @property {number} silenceSeconds
 * @property {number} silenceThreshold
 * @property {number} nextDeliverySeq
 * @property {boolean} stopJoinedSent
 * @property {VoiceSegment[]} segments
 * @property {Promise<void>[]} asrTasks
 * @property {(() => void)[]} finalizeWaiters
 * @property {string[]} waveBars
 * @property {number} levelPct
 * @property {number} lastWavePushAt
 */

/** @type {RecordingRun | null} */
let activeRun = null

/** @type {RecordingRun | null} */
let lastRun = null

/** @type {string[]} */
let pendingDraftParts = []

/** @type {number} */
let runCounter = 0

/** @type {number | null} */
let tickTimer = null

/** @type {number | null} */
let flashTimer = null

/** @type {{ text: string; tone: 'success' | 'danger' | 'warning' } | null} */
let flashBadge = null

/** @type {number} */
let inFlightCount = 0

/** @type {boolean} */
let polishingNow = false

/** @type {string} */
let lastFinalText = ''

/** @type {boolean} */
let lastFinalPolished = false

/** @type {string | null} */
let lastErrorMessage = null

/** @type {{ platform: string; devices: { value: string; label: string }[]; error?: string } | null} */
let cachedDeviceList = null

/** @type {string | null} */
let cachedSelectedDevice = null

/** @type {'darwin' | 'linux' | 'win32' | null} */
let cachedPlatform = null

/** @type {Map<string, string | null>} */
const binaryCache = new Map()

/** @type {boolean} */
let macMicAuthorized = false

/**
 * Detect host OS directly via Kettu process.run (no Node internals).
 * @returns {Promise<'darwin' | 'linux' | 'win32'>}
 */
async function detectPlatform() {
  if (cachedPlatform) return cachedPlatform
  try {
    const res = await kettu.call('process.run', { command: 'uname', args: ['-s'], timeoutMs: 3000 })
    const out = (res.stdout || '').trim().toLowerCase()
    if (out.includes('darwin')) {
      cachedPlatform = 'darwin'
      return cachedPlatform
    }
    if (out.includes('linux')) {
      cachedPlatform = 'linux'
      return cachedPlatform
    }
  } catch {
    // uname absent on Windows
  }
  cachedPlatform = 'win32'
  return cachedPlatform
}

/**
 * Probe candidate binary paths using direct process.run and cache the first working one.
 * @param {string} key
 * @param {string[]} candidates
 * @param {string} versionArg
 * @returns {Promise<string | null>}
 */
async function findBinary(key, candidates, versionArg) {
  if (binaryCache.has(key)) return binaryCache.get(key) ?? null
  for (const bin of candidates) {
    try {
      const res = await kettu.call('process.run', { command: bin, args: [versionArg], timeoutMs: 3000 })
      if (res.exitCode === 0 || (res.stdout + res.stderr).trim().length > 0) {
        binaryCache.set(key, bin)
        return bin
      }
    } catch {
      // try next candidate
    }
  }
  binaryCache.set(key, null)
  return null
}

/**
 * Check/request macOS AVFoundation microphone permission via /usr/bin/swift once.
 * @param {string} locale
 * @returns {Promise<{ ok: true } | { ok: false; error: string }>}
 */
async function ensureMacMicPermission(locale) {
  if (macMicAuthorized) return { ok: true }
  try {
    const res = await kettu.call('process.run', {
      command: '/usr/bin/swift',
      args: ['-e', SWIFT_MIC_AUTH_SCRIPT],
      timeoutMs: 30000,
    })
    const out = (res.stdout || '').trim()
    if (out.includes('AUTHORIZED')) {
      macMicAuthorized = true
      return { ok: true }
    }
    if (out.includes('DENIED')) {
      return {
        ok: false,
        error: t(
          locale,
          '未获得麦克风权限：请在「系统设置 → 隐私与安全性 → 麦克风」中允许 Kettu 后重试',
          'Microphone permission denied by macOS. Allow Kettu in System Settings → Privacy & Security → Microphone.',
        ),
      }
    }
  } catch {
    // Swift unavailable (e.g. macOS without CLI tools); proceed directly to recorder.
  }
  return { ok: true }
}

/**
 * Parse ffmpeg AVFoundation / DirectShow device listing text into dropdown options.
 * @param {'darwin' | 'win32'} platform
 * @param {string} text
 * @returns {{ value: string; label: string }[]}
 */
function parseFfmpegDevices(platform, text) {
  /** @type {{ value: string; label: string }[]} */
  const devices = []
  const seen = new Set()
  const add = (/** @type {string} */ value, /** @type {string} */ label) => {
    if (!value || seen.has(value)) return
    seen.add(value)
    devices.push({ value, label })
  }
  let inAudio = false
  for (const line of text.split(/\r?\n/)) {
    if (platform === 'darwin') {
      if (/AVFoundation audio devices/i.test(line)) {
        inAudio = true
        continue
      }
      if (/AVFoundation video devices/i.test(line)) {
        inAudio = false
        continue
      }
      if (inAudio) {
        const m = line.match(/\[(\d+)\]\s+(.+)$/)
        if (m) add(`:${m[1]}`, `${m[2].trim()} (:${m[1]})`)
      }
    } else {
      if (/DirectShow audio devices/i.test(line)) {
        inAudio = true
        continue
      }
      if (/DirectShow video devices/i.test(line)) {
        inAudio = false
        continue
      }
      const tagged = line.match(/"([^"]+)"\s*\(audio\)/i)
      if (tagged) {
        add(tagged[1], tagged[1])
        continue
      }
      if (inAudio) {
        const m = line.match(/"([^"]+)"/)
        if (m) add(m[1], m[1])
      }
    }
  }
  return devices.slice(0, 40)
}

/**
 * Read user's dropdown-selected microphone device from plugin storage.
 * @returns {Promise<string>}
 */
async function loadSelectedDevice() {
  if (cachedSelectedDevice !== null) return cachedSelectedDevice
  try {
    const saved = await kettu.call('storage.get', STORAGE_SELECTED_DEVICE_KEY)
    cachedSelectedDevice = typeof saved === 'string' ? saved.trim() : ''
  } catch {
    cachedSelectedDevice = ''
  }
  return cachedSelectedDevice
}

/**
 * Save user's dropdown-selected microphone device to plugin storage.
 * @param {string} device
 */
async function saveSelectedDevice(device) {
  cachedSelectedDevice = device.trim()
  await kettu.call('storage.set', STORAGE_SELECTED_DEVICE_KEY, cachedSelectedDevice)
}

/**
 * Detect available local microphone devices across macOS, Windows, and Linux directly via process.run.
 * @param {boolean} [force]
 */
async function detectAudioDevices(force = false) {
  if (cachedDeviceList && !force) return cachedDeviceList
  if (force) binaryCache.clear()

  const platform = await detectPlatform()
  /** @type {{ value: string; label: string }[]} */
  let devices = []

  if (platform === 'darwin') {
    const ffmpeg = await findBinary(
      'ffmpeg',
      ['ffmpeg', '/opt/homebrew/bin/ffmpeg', '/usr/local/bin/ffmpeg'],
      '-version',
    )
    if (ffmpeg) {
      try {
        const res = await kettu.call('process.run', {
          command: ffmpeg,
          args: ['-hide_banner', '-f', 'avfoundation', '-list_devices', 'true', '-i', ''],
          timeoutMs: 4000,
        })
        devices = parseFfmpegDevices('darwin', `${res.stderr || ''}\n${res.stdout || ''}`)
      } catch {
        // ignore probe failure
      }
    }
  } else if (platform === 'win32') {
    const ffmpeg = await findBinary('ffmpeg', ['ffmpeg'], '-version')
    if (ffmpeg) {
      try {
        const res = await kettu.call('process.run', {
          command: ffmpeg,
          args: ['-hide_banner', '-list_devices', 'true', '-f', 'dshow', '-i', 'dummy'],
          timeoutMs: 4000,
        })
        devices = parseFfmpegDevices('win32', `${res.stderr || ''}\n${res.stdout || ''}`)
      } catch {
        // ignore probe failure
      }
    }
  } else {
    try {
      const p = await kettu.call('process.run', {
        command: 'pactl',
        args: ['list', 'short', 'sources'],
        timeoutMs: 3000,
      })
      if (p.exitCode === 0 && p.stdout) {
        for (const line of p.stdout.split(/\r?\n/)) {
          const cols = line.trim().split(/\s+/)
          if (cols[1] && !cols[1].endsWith('.monitor')) {
            devices.push({ value: cols[1], label: cols[1] })
          }
        }
      }
    } catch {
      // pactl absent, try arecord
    }
    if (devices.length === 0) {
      try {
        const a = await kettu.call('process.run', {
          command: 'arecord',
          args: ['-l'],
          timeoutMs: 3000,
        })
        if (a.exitCode === 0 && a.stdout) {
          for (const line of a.stdout.split(/\r?\n/)) {
            const m = line.match(
              /^card\s+(\d+):[^\[]*\[([^\]]+)\],\s*device\s+(\d+):[^\[]*\[([^\]]+)\]/i,
            )
            if (m) {
              devices.push({
                value: `plughw:${m[1]},${m[3]}`,
                label: `${m[2].trim()} - ${m[4].trim()}`,
              })
            }
          }
        }
      } catch {
        // ignore
      }
    }
  }

  cachedDeviceList = { platform, devices: devices.slice(0, 40) }
  return cachedDeviceList
}

/**
 * Check whether at least one supported recorder (+ framer on POSIX) is ready on this computer.
 * @returns {Promise<{ platform: 'darwin' | 'linux' | 'win32'; ready: boolean; recorderName: string | null; missingPython: boolean }>}
 */
async function checkRecorderEnvironment() {
  const platform = await detectPlatform()
  const isWin = platform === 'win32'
  let recorderName = null

  if (platform === 'linux') {
    if (await findBinary('arecord', ['arecord', '/usr/bin/arecord'], '--version')) {
      recorderName = 'arecord'
    }
  }
  if (!recorderName) {
    if (
      await findBinary(
        'ffmpeg',
        isWin ? ['ffmpeg'] : ['ffmpeg', '/opt/homebrew/bin/ffmpeg', '/usr/local/bin/ffmpeg'],
        '-version',
      )
    ) {
      recorderName = 'ffmpeg'
    }
  }
  if (!recorderName) {
    if (
      await findBinary(
        isWin ? 'sox' : 'rec',
        isWin ? ['sox'] : ['rec', '/opt/homebrew/bin/rec', '/usr/local/bin/rec'],
        '--version',
      )
    ) {
      recorderName = 'sox'
    }
  }

  let missingPython = false
  if (!isWin) {
    const py = await findBinary(
      'python3',
      ['python3', '/usr/bin/python3', '/opt/homebrew/bin/python3', '/usr/local/bin/python3'],
      '--version',
    )
    missingPython = !py
  }

  return {
    platform,
    ready: Boolean(recorderName && !missingPython),
    recorderName,
    missingPython,
  }
}

/**
 * Build an OS-tailored prompt for `ui.compose` so the user's Kettu agent can install the recorder.
 * @param {'darwin' | 'linux' | 'win32'} platform
 * @param {string} locale
 * @returns {string}
 */
function buildRecorderInstallPrompt(platform, locale) {
  if (platform === 'darwin') {
    return t(
      locale,
      '请帮我为 Kettu 的「DeepSeek 语音输入」插件配置 macOS 录音环境：检查本机是否已安装 ffmpeg（或 sox）以及 python3；如缺少 ffmpeg，请使用 Homebrew 执行 brew install ffmpeg 安装，安装完成后验证 ffmpeg -version 与可用麦克风输入设备列表。',
      'Help me set up the macOS audio recorder for the Kettu "DeepSeek Voice Input" plugin: check whether ffmpeg (or sox) and python3 are installed; if ffmpeg is missing, install it with Homebrew (`brew install ffmpeg`), then verify `ffmpeg -version` and list available audio input devices.',
    )
  }
  if (platform === 'win32') {
    return t(
      locale,
      '请帮我为 Kettu 的「DeepSeek 语音输入」插件配置 Windows 录音环境：检查本机是否已安装 ffmpeg（或 sox）；如未安装，请使用 winget install Gyan.FFmpeg（或 scoop/choco）安装 ffmpeg 并确认已加入 PATH，完成后验证 ffmpeg -version 和 DirectShow 音频输入设备列表。',
      'Help me set up the Windows audio recorder for the Kettu "DeepSeek Voice Input" plugin: check whether ffmpeg (or sox) is installed; if missing, install ffmpeg via `winget install Gyan.FFmpeg` (or scoop/choco) and ensure it is on PATH, then verify `ffmpeg -version` and list DirectShow audio input devices.',
    )
  }
  return t(
    locale,
    '请帮我为 Kettu 的「DeepSeek 语音输入」插件配置 Linux 录音环境：检查是否已安装 arecord（alsa-utils）、sox 或 ffmpeg 以及 python3；如缺少录音工具，请使用当前发行版的包管理器安装 alsa-utils 或 ffmpeg，并验证录音命令可用。',
    'Help me set up the Linux audio recorder for the Kettu "DeepSeek Voice Input" plugin: check whether arecord (alsa-utils), sox, or ffmpeg and python3 are installed; if missing, install alsa-utils or ffmpeg with my distro package manager and verify it works.',
  )
}

/**
 * Open a new Kettu session prefilled with the recorder installation prompt (never auto-sends).
 * @param {string} locale
 */
async function openRecorderInstallSession(locale) {
  const platform = await detectPlatform()
  const prompt = buildRecorderInstallPrompt(platform, locale)
  await kettu.call('ui.compose', {
    project: null,
    text: prompt,
    focus: true,
  })
}

/**
 * Build a setup notice block when no local audio recorder is installed yet.
 * @param {'darwin' | 'linux' | 'win32'} platform
 * @param {boolean} missingPython
 * @param {string} locale
 * @returns {import('@kettuai/plugin-api').NoticeBlock}
 */
function buildMissingRecorderNotice(platform, missingPython, locale) {
  const detail = missingPython
    ? t(
        locale,
        '缺少 python3 用于流式编码音频帧，点击下方按钮可打开新会话让智能体帮你安装。',
        'python3 is missing for streaming audio frames. Click below to open a prefilled agent session to install it.',
      )
    : platform === 'darwin'
      ? t(
          locale,
          '本机尚未检测到 ffmpeg 或 sox。点击下方按钮将打开一个预填好指令的新会话，按回车即可让智能体自动安装。',
          'No ffmpeg or sox found on this Mac. Click below to open a prefilled agent session and press Enter to install it.',
        )
      : platform === 'win32'
        ? t(
            locale,
            '本机尚未检测到 ffmpeg 或 sox。点击下方按钮将打开一个预填好指令的新会话，按回车即可让智能体自动安装。',
            'No ffmpeg or sox found on Windows. Click below to open a prefilled agent session and press Enter to install it.',
          )
        : t(
            locale,
            '本机尚未检测到 arecord、sox 或 ffmpeg。点击下方按钮将打开一个预填好指令的新会话，按回车即可让智能体自动安装。',
            'No arecord, sox, or ffmpeg found on Linux. Click below to open a prefilled agent session and press Enter to install it.',
          )

  return {
    type: 'notice',
    tone: 'warning',
    title: t(locale, '需要安装本机录音工具', 'Local audio recorder required'),
    text: detail,
    actions: [
      {
        id: 'install-recorder',
        label: t(locale, '让智能体一键安装录音环境', 'Ask agent to install recorder'),
        icon: 'tool',
      },
    ],
  }
}

/**
 * Build the cross-platform recorder command line (piped to unbuffered base64 PCM framer).
 * @param {'darwin' | 'linux' | 'win32'} platform
 * @param {'auto' | 'ffmpeg' | 'sox' | 'arecord'} requested
 * @param {string} device
 * @param {string} locale
 * @returns {Promise<{ ok: true; backend: string; command: string; env?: Record<string, string> } | { ok: false; error: string }>}
 */
async function buildRecorderPipeline(platform, requested, device, locale) {
  const isWin = platform === 'win32'
  const q = isWin ? quoteWin : quotePosix
  const joinArgs = (/** @type {string} */ bin, /** @type {string[]} */ args) =>
    [q(bin), ...args.map(q)].join(' ')

  const order =
    requested !== 'auto'
      ? [requested]
      : platform === 'darwin'
        ? /** @type {const} */ (['ffmpeg', 'sox'])
        : platform === 'linux'
          ? /** @type {const} */ (['arecord', 'sox', 'ffmpeg'])
          : /** @type {const} */ (['ffmpeg', 'sox'])

  /** @type {{ backend: string; captureCmd: string; env?: Record<string, string> } | null} */
  let chosen = null

  for (const name of order) {
    if (name === 'ffmpeg') {
      const bin = await findBinary(
        'ffmpeg',
        isWin ? ['ffmpeg'] : ['ffmpeg', '/opt/homebrew/bin/ffmpeg', '/usr/local/bin/ffmpeg'],
        '-version',
      )
      if (!bin) continue
      if (platform === 'darwin') {
        const input = device ? (device.startsWith(':') ? device : `:${device}`) : ':default'
        chosen = {
          backend: 'ffmpeg',
          captureCmd: joinArgs(bin, [
            '-hide_banner',
            '-loglevel',
            'error',
            '-f',
            'avfoundation',
            '-i',
            input,
            '-ac',
            '1',
            '-ar',
            '16000',
            '-f',
            's16le',
            'pipe:1',
          ]),
        }
        break
      }
      if (platform === 'win32') {
        let target = device
        if (!target) {
          const detected = await detectAudioDevices(false)
          target = detected.devices[0]?.value ?? ''
        }
        if (!target) continue
        chosen = {
          backend: 'ffmpeg',
          captureCmd: joinArgs(bin, [
            '-hide_banner',
            '-loglevel',
            'error',
            '-f',
            'dshow',
            '-i',
            `audio=${target}`,
            '-ac',
            '1',
            '-ar',
            '16000',
            '-f',
            's16le',
            'pipe:1',
          ]),
        }
        break
      }
      const linuxInput = device || 'default'
      chosen = {
        backend: 'ffmpeg',
        captureCmd: joinArgs(bin, [
          '-hide_banner',
          '-loglevel',
          'error',
          '-f',
          'pulse',
          '-i',
          linuxInput,
          '-ac',
          '1',
          '-ar',
          '16000',
          '-f',
          's16le',
          'pipe:1',
        ]),
      }
      break
    }

    if (name === 'sox') {
      const bin = await findBinary(
        isWin ? 'sox' : 'rec',
        isWin ? ['sox'] : ['rec', '/opt/homebrew/bin/rec', '/usr/local/bin/rec'],
        '--version',
      )
      if (!bin) continue
      const env = device ? { AUDIODEV: device } : undefined
      if (isWin) {
        chosen = {
          backend: 'sox',
          captureCmd: joinArgs(bin, [
            '-q',
            '-t',
            'waveaudio',
            device || 'default',
            '-t',
            'raw',
            '-r',
            '16000',
            '-e',
            'signed-integer',
            '-b',
            '16',
            '-c',
            '1',
            '-',
          ]),
          env,
        }
      } else {
        chosen = {
          backend: 'sox',
          captureCmd: joinArgs(bin, [
            '-q',
            '-t',
            'raw',
            '-r',
            '16000',
            '-e',
            'signed-integer',
            '-b',
            '16',
            '-c',
            '1',
            '-',
          ]),
          env,
        }
      }
      break
    }

    if (name === 'arecord' && platform === 'linux') {
      const bin = await findBinary('arecord', ['arecord', '/usr/bin/arecord'], '--version')
      if (!bin) continue
      const args = ['-q', '-f', 'S16_LE', '-r', '16000', '-c', '1', '-t', 'raw']
      if (device) args.push('-D', device)
      chosen = { backend: 'arecord', captureCmd: joinArgs(bin, args) }
      break
    }
  }

  if (!chosen) {
    return {
      ok: false,
      error: t(
        locale,
        '未检测到可用的录音工具，请安装 ffmpeg（macOS 可运行 brew install ffmpeg）或 sox',
        'No supported audio recorder found. Install ffmpeg (macOS: brew install ffmpeg) or sox.',
      ),
    }
  }

  if (isWin) {
    const framer = `powershell -NoProfile -Command ${quoteWin(POWERSHELL_PCM_FRAMER)}`
    return {
      ok: true,
      backend: chosen.backend,
      command: `${chosen.captureCmd} | ${framer}`,
      env: chosen.env,
    }
  }

  const py = await findBinary(
    'python3',
    ['python3', '/usr/bin/python3', '/opt/homebrew/bin/python3', '/usr/local/bin/python3'],
    '--version',
  )
  if (!py) {
    return {
      ok: false,
      error: t(
        locale,
        '未检测到 python3，无法流式编码麦克风音频',
        'python3 is required on macOS/Linux to stream base64 PCM audio frames.',
      ),
    }
  }
  const framer = joinArgs(py, ['-u', '-c', PYTHON_PCM_FRAMER])
  return {
    ok: true,
    backend: chosen.backend,
    command: `${chosen.captureCmd} | ${framer}`,
    env: chosen.env,
  }
}

/**
 * Build reusable Microphone Selector FormBlock for the plugin page and side panel.
 * @param {string} locale
 * @param {string} selectedDevice
 * @param {string} manualOverride
 * @param {{ platform: string; devices: { value: string; label: string }[]; error?: string }} detected
 * @returns {import('@kettuai/plugin-api').FormBlock}
 */
function buildMicSelectorForm(locale, selectedDevice, manualOverride, detected) {
  /** @type {{ value: string; label: string }[]} */
  const options = [
    {
      value: DEFAULT_MIC_OPTION_VALUE,
      label: t(locale, '系统默认麦克风（推荐）', 'System default microphone (Recommended)'),
    },
    ...detected.devices,
  ]
  const currentValue = selectedDevice || DEFAULT_MIC_OPTION_VALUE
  if (selectedDevice && !options.some((o) => o.value === selectedDevice)) {
    options.push({
      value: selectedDevice,
      label: t(locale, `已保存设备：${selectedDevice}`, `Saved device: ${selectedDevice}`),
    })
  }
  return {
    type: 'form',
    id: 'mic-select-form',
    title: t(locale, '选择麦克风设备', 'Choose Microphone'),
    fields: [
      {
        type: 'choice',
        key: 'device',
        label: t(locale, '麦克风输入设备', 'Microphone input device'),
        description: manualOverride
          ? t(
              locale,
              `当前设置项中手动覆盖了「${manualOverride}」；清空该设置项后此下拉选择生效。`,
              `Manual override "${manualOverride}" is set in Settings; clear it to use this dropdown.`,
            )
          : detected.devices.length > 0
            ? t(
                locale,
                `已自动检测到 ${detected.devices.length} 个音频输入设备（支持 macOS / Windows / Linux）。`,
                `Detected ${detected.devices.length} local audio input device(s).`,
              )
            : t(
                locale,
                '未列出具体设备（请确认已安装 ffmpeg / arecord），默认使用系统麦克风。',
                'No device list returned (ensure ffmpeg or arecord is installed); using system default.',
              ),
        options,
        value: currentValue,
      },
    ],
    submit: {
      id: 'save-mic',
      label: t(locale, '保存麦克风选择', 'Save microphone'),
      icon: 'check',
    },
    actions: [
      {
        id: 'refresh-mics',
        label: t(locale, '刷新设备列表', 'Refresh devices'),
        icon: 'reload',
      },
    ],
  }
}

/** @type {string} */
let lastLocale = 'en'

/** @type {boolean} */
let hasApiKeyCached = true

const WAVE_CHARS = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█']
const WAVE_LENGTH = 8
const WAVE_PUSH_INTERVAL_MS = 280

// ---- Pure-JS binary, Base64, UTF-8, WAV & VAD helpers ------------------------------------------

const BASE64_CHARS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'
const BASE64_LOOKUP = (() => {
  const table = new Int16Array(128)
  table.fill(-1)
  for (let i = 0; i < BASE64_CHARS.length; i++) {
    table[BASE64_CHARS.charCodeAt(i)] = i
  }
  return table
})()

/**
 * Pure-JS Base64 encoder for Uint8Array (sandbox has no Buffer or btoa).
 * @param {Uint8Array} bytes
 * @returns {string}
 */
function encodeBase64(bytes) {
  const len = bytes.length
  const parts = []
  let out = ''
  for (let i = 0; i < len; i += 3) {
    const b0 = bytes[i]
    const has1 = i + 1 < len
    const has2 = i + 2 < len
    const b1 = has1 ? bytes[i + 1] : 0
    const b2 = has2 ? bytes[i + 2] : 0
    const triplet = (b0 << 16) | (b1 << 8) | b2
    out +=
      BASE64_CHARS[(triplet >> 18) & 63] +
      BASE64_CHARS[(triplet >> 12) & 63] +
      (has1 ? BASE64_CHARS[(triplet >> 6) & 63] : '=') +
      (has2 ? BASE64_CHARS[triplet & 63] : '=')
    if (out.length >= 16384) {
      parts.push(out)
      out = ''
    }
  }
  if (out.length > 0) parts.push(out)
  return parts.join('')
}

/**
 * Pure-JS Base64 decoder to Uint8Array (sandbox has no Buffer or atob).
 * @param {string} str
 * @returns {Uint8Array}
 */
function decodeBase64(str) {
  const cleaned = str.replace(/\s+/g, '')
  const len = cleaned.length
  if (len === 0) return new Uint8Array(0)
  let padding = 0
  if (cleaned.endsWith('==')) padding = 2
  else if (cleaned.endsWith('=')) padding = 1
  const outLen = Math.max(0, Math.floor((len * 3) / 4) - padding)
  const out = new Uint8Array(outLen)
  let pos = 0
  for (let i = 0; i < len; i += 4) {
    const c0 = cleaned.charCodeAt(i)
    const c1 = cleaned.charCodeAt(i + 1)
    const c2 = i + 2 < len ? cleaned.charCodeAt(i + 2) : 61
    const c3 = i + 3 < len ? cleaned.charCodeAt(i + 3) : 61
    const v0 = c0 < 128 ? BASE64_LOOKUP[c0] : -1
    const v1 = c1 < 128 ? BASE64_LOOKUP[c1] : -1
    const v2 = c2 === 61 ? 0 : c2 < 128 ? BASE64_LOOKUP[c2] : -1
    const v3 = c3 === 61 ? 0 : c3 < 128 ? BASE64_LOOKUP[c3] : -1
    if (v0 < 0 || v1 < 0 || v2 < 0 || v3 < 0) continue
    const triplet = (v0 << 18) | (v1 << 12) | (v2 << 6) | v3
    if (pos < outLen) out[pos++] = (triplet >> 16) & 0xff
    if (pos < outLen) out[pos++] = (triplet >> 8) & 0xff
    if (pos < outLen) out[pos++] = triplet & 0xff
  }
  return pos === outLen ? out : out.subarray(0, pos)
}

/**
 * Pure-JS UTF-8 string encoder.
 * @param {string} text
 * @returns {Uint8Array}
 */
function utf8Encode(text) {
  /** @type {number[]} */
  const out = []
  for (let i = 0; i < text.length; i++) {
    let code = text.charCodeAt(i)
    if (code >= 0xd800 && code <= 0xdbff && i + 1 < text.length) {
      const next = text.charCodeAt(i + 1)
      if (next >= 0xdc00 && next <= 0xdfff) {
        code = ((code - 0xd800) << 10) + (next - 0xdc00) + 0x10000
        i++
      }
    }
    if (code < 0x80) {
      out.push(code)
    } else if (code < 0x800) {
      out.push(0xc0 | (code >> 6), 0x80 | (code & 0x3f))
    } else if (code < 0x10000) {
      out.push(0xe0 | (code >> 12), 0x80 | ((code >> 6) & 0x3f), 0x80 | (code & 0x3f))
    } else {
      out.push(
        0xf0 | (code >> 18),
        0x80 | ((code >> 12) & 0x3f),
        0x80 | ((code >> 6) & 0x3f),
        0x80 | (code & 0x3f),
      )
    }
  }
  return new Uint8Array(out)
}

/**
 * Build a 16-bit PCM RIFF/WAVE binary buffer from raw little-endian s16le chunks.
 * @param {Uint8Array[]} chunks
 * @param {number} totalPcmBytes
 * @param {number} [sampleRate]
 * @returns {Uint8Array}
 */
function buildWavBytes(chunks, totalPcmBytes, sampleRate = SAMPLE_RATE) {
  const dataSize = totalPcmBytes - (totalPcmBytes % 2)
  const wav = new Uint8Array(44 + dataSize)
  const view = new DataView(wav.buffer)
  const writeAscii = (/** @type {number} */ offset, /** @type {string} */ str) => {
    for (let i = 0; i < str.length; i++) wav[offset + i] = str.charCodeAt(i)
  }
  const byteRate = sampleRate * CHANNELS * (BITS_PER_SAMPLE / 8)
  const blockAlign = CHANNELS * (BITS_PER_SAMPLE / 8)

  writeAscii(0, 'RIFF')
  view.setUint32(4, 36 + dataSize, true)
  writeAscii(8, 'WAVE')
  writeAscii(12, 'fmt ')
  view.setUint32(16, 16, true)
  view.setUint16(20, 1, true)
  view.setUint16(22, CHANNELS, true)
  view.setUint32(24, sampleRate, true)
  view.setUint32(28, byteRate, true)
  view.setUint16(32, blockAlign, true)
  view.setUint16(34, BITS_PER_SAMPLE, true)
  writeAscii(36, 'data')
  view.setUint32(40, dataSize, true)

  let offset = 44
  let remaining = dataSize
  for (const chunk of chunks) {
    if (remaining <= 0) break
    const take = Math.min(chunk.length, remaining)
    wav.set(take === chunk.length ? chunk : chunk.subarray(0, take), offset)
    offset += take
    remaining -= take
  }
  return wav
}

/**
 * Compute RMS amplitude (0..32768) for 16-bit signed little-endian PCM bytes.
 * @param {Uint8Array} bytes
 * @returns {number}
 */
function computePcmRms(bytes) {
  const sampleCount = Math.floor(bytes.length / 2)
  if (sampleCount === 0) return 0
  const view = new DataView(bytes.buffer, bytes.byteOffset, sampleCount * 2)
  let sumSq = 0
  for (let i = 0; i < sampleCount; i++) {
    const sample = view.getInt16(i * 2, true)
    sumSq += sample * sample
  }
  return Math.sqrt(sumSq / sampleCount)
}

/**
 * Convert PCM RMS amplitude (0..32768) into a visual waveform bar ('▁'..'█') and 0..100 level.
 * Uses a logarithmic curve so normal speech moves smoothly across all 8 levels.
 * @param {number} rms
 * @returns {{ bar: string; pct: number }}
 */
function rmsToWave(rms) {
  if (rms < 110) return { bar: WAVE_CHARS[0], pct: 4 }
  const norm = Math.max(0, Math.min(1, Math.log10(rms / 100) / Math.log10(45)))
  const idx = Math.max(0, Math.min(WAVE_CHARS.length - 1, Math.round(norm * (WAVE_CHARS.length - 1))))
  const pct = Math.max(6, Math.min(100, Math.round(norm * 100)))
  return { bar: WAVE_CHARS[idx], pct }
}

/**
 * Format milliseconds as MM:SS.
 * @param {number} ms
 * @returns {string}
 */
function formatClock(ms) {
  const sec = Math.max(0, Math.floor(ms / 1000))
  const m = Math.floor(sec / 60)
  const s = sec % 60
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`
}

/**
 * Join multiple transcribed segments naturally (no extra spaces between CJK text).
 * @param {string[]} parts
 * @returns {string}
 */
function joinSegments(parts) {
  const clean = parts.map((p) => p.trim()).filter(Boolean)
  if (clean.length <= 1) return clean[0] ?? ''
  let out = clean[0]
  for (let i = 1; i < clean.length; i++) {
    const prev = out[out.length - 1] ?? ''
    const next = clean[i][0] ?? ''
    const needsSpace = /[A-Za-z0-9]$/.test(prev) && /^[A-Za-z0-9]/.test(next)
    out += (needsSpace ? ' ' : '') + clean[i]
  }
  return out
}

// ---- Localization helper -----------------------------------------------------------------------

/**
 * @param {string | undefined} locale
 * @returns {boolean}
 */
function isZh(locale) {
  return String(locale || lastLocale || 'en')
    .toLowerCase()
    .startsWith('zh')
}

/**
 * @param {string | undefined} locale
 * @param {string} zh
 * @param {string} en
 * @returns {string}
 */
function t(locale, zh, en) {
  return isZh(locale) ? zh : en
}

// ---- Settings ----------------------------------------------------------------------------------

async function readSettings() {
  const [
    apiKey,
    polishWithDeepSeekRaw,
    polishPromptRaw,
    autoOpenPanelRaw,
    submitModeRaw,
    segmentSecondsRaw,
    silenceSplitRaw,
    silenceSecondsRaw,
    autoFinishSecondsRaw,
    silenceThresholdRaw,
    recorderRaw,
    inputDeviceRaw,
  ] = await Promise.all([
    kettu.call('settings.secret', 'deepseekApiKey'),
    kettu.call('settings.get', 'polishWithDeepSeek'),
    kettu.call('settings.get', 'polishPrompt'),
    kettu.call('settings.get', 'autoOpenPanel'),
    kettu.call('settings.get', 'submitMode'),
    kettu.call('settings.get', 'segmentSeconds'),
    kettu.call('settings.get', 'silenceSplit'),
    kettu.call('settings.get', 'silenceSeconds'),
    kettu.call('settings.get', 'autoFinishSeconds'),
    kettu.call('settings.get', 'silenceThreshold'),
    kettu.call('settings.get', 'recorder'),
    kettu.call('settings.get', 'inputDevice'),
  ])

  const polishWithDeepSeek = polishWithDeepSeekRaw === true
  const polishPrompt = typeof polishPromptRaw === 'string' ? polishPromptRaw.trim() : ''
  const autoOpenPanel = autoOpenPanelRaw !== false

  /** @type {SubmitMode} */
  const submitMode =
    submitModeRaw === 'segment' || submitModeRaw === 'stop' ? submitModeRaw : 'composer'

  const segNum = typeof segmentSecondsRaw === 'number' ? segmentSecondsRaw : 30
  const segmentSeconds = Math.max(5, Math.min(MAX_SEGMENT_SECONDS_LIMIT, Math.round(segNum)))

  const silenceSplit = silenceSplitRaw !== false
  const silSecNum = typeof silenceSecondsRaw === 'number' ? silenceSecondsRaw : 2.5
  const silenceSeconds = Math.max(1, Math.min(10, silSecNum))

  const autoFinNum = typeof autoFinishSecondsRaw === 'number' ? autoFinishSecondsRaw : 4
  const autoFinishSeconds = Math.max(0, Math.min(15, autoFinNum))

  const thrNum = typeof silenceThresholdRaw === 'number' ? silenceThresholdRaw : 400
  const silenceThreshold = Math.max(50, Math.min(4000, Math.round(thrNum)))

  const recorder =
    recorderRaw === 'ffmpeg' || recorderRaw === 'sox' || recorderRaw === 'arecord'
      ? recorderRaw
      : 'auto'

  const manualDevice = typeof inputDeviceRaw === 'string' ? inputDeviceRaw.trim() : ''
  const storedDevice = await loadSelectedDevice()
  const inputDevice = manualDevice || storedDevice

  return {
    apiKey: apiKey ? apiKey.trim() : '',
    polishWithDeepSeek,
    polishPrompt,
    autoOpenPanel,
    submitMode,
    segmentSeconds,
    silenceSplit,
    silenceSeconds,
    autoFinishSeconds,
    silenceThreshold,
    recorder,
    inputDevice,
    manualDevice,
    storedDevice,
  }
}

// ---- DeepSeek ASR API client -------------------------------------------------------------------

/**
 * @param {number} status
 * @param {string} body
 * @param {string} locale
 * @returns {string}
 */
function formatDeepSeekError(status, body, locale) {
  let detail = ''
  try {
    const parsed = JSON.parse(body)
    detail = String(parsed?.error?.message ?? parsed?.message ?? '').trim()
  } catch {
    detail = body.trim().slice(0, 140)
  }
  const suffix = detail ? ` (${detail.slice(0, 120)})` : ''
  if (status === 401 || status === 403) {
    return t(
      locale,
      `DeepSeek API Key 无效或无权限，请检查插件设置${suffix}`,
      `Invalid DeepSeek API key. Check plugin settings${suffix}`,
    )
  }
  if (status === 402) {
    return t(
      locale,
      `DeepSeek 账号余额不足，请充值后重试${suffix}`,
      `Insufficient DeepSeek account balance${suffix}`,
    )
  }
  if (status === 400) {
    return t(
      locale,
      `DeepSeek 拒绝了该音频格式${suffix}`,
      `DeepSeek rejected the audio format${suffix}`,
    )
  }
  if (status === 413) {
    return t(
      locale,
      '单段音频超过 DeepSeek 8 MiB 上限，请调小分段时长',
      'Audio segment exceeds DeepSeek 8 MiB limit; lower max segment duration.',
    )
  }
  if (status === 429) {
    return t(
      locale,
      `DeepSeek 语音接口并发受限（429），请稍后重试${suffix}`,
      `DeepSeek ASR rate limit reached (429); retry shortly${suffix}`,
    )
  }
  if (status === 503 || status === 504 || status === 408) {
    return t(
      locale,
      `DeepSeek 语音服务繁忙或超时（${status}），请重试${suffix}`,
      `DeepSeek ASR busy or timed out (${status}); please retry${suffix}`,
    )
  }
  return t(
    locale,
    `DeepSeek 语音转文字失败（HTTP ${status}）${suffix}`,
    `DeepSeek ASR failed (HTTP ${status})${suffix}`,
  )
}

/**
 * Upload one 16-bit PCM WAV segment to POST https://api.deepseek.com/v1/tools/asr.
 * @param {Uint8Array} wavBytes
 * @param {string} apiKey
 * @param {number} seq
 * @param {string} locale
 */
async function callDeepSeekAsrOnce(wavBytes, apiKey, seq, locale) {
  if (wavBytes.length > MAX_DEEPSEEK_AUDIO_BYTES) {
    throw new Error(formatDeepSeekError(413, '', locale))
  }
  const randomHex = await kettu.call('random.bytes', 12)
  const boundary = `----KettuDeepSeekASR${randomHex}`
  const head = utf8Encode(
    `--${boundary}\r\n` +
      `Content-Disposition: form-data; name="file"; filename="segment-${seq}.wav"\r\n` +
      `Content-Type: audio/wav\r\n\r\n`,
  )
  const tail = utf8Encode(`\r\n--${boundary}--\r\n`)
  const totalSize = head.length + wavBytes.length + tail.length

  const { handle } = await kettu.call('network.start', DEEPSEEK_ASR_URL, {
    method: 'POST',
    headers: {
      authorization: `Bearer ${apiKey}`,
      'content-type': `multipart/form-data; boundary=${boundary}`,
    },
    size: totalSize,
  })

  try {
    await kettu.call('network.write', handle, encodeBase64(head), { encoding: 'base64' })
    for (let offset = 0; offset < wavBytes.length; offset += UPLOAD_CHUNK_BYTES) {
      const slice = wavBytes.subarray(offset, Math.min(offset + UPLOAD_CHUNK_BYTES, wavBytes.length))
      await kettu.call('network.write', handle, encodeBase64(slice), { encoding: 'base64' })
    }
    await kettu.call('network.write', handle, encodeBase64(tail), { encoding: 'base64' })

    const response = await kettu.call('network.finish', handle, { timeoutMs: 90000 })
    if (!response) {
      throw new Error(t(locale, 'DeepSeek 未返回响应', 'DeepSeek returned no response'))
    }

    let body = ''
    for (let done = false; !done; ) {
      const part = await kettu.call('network.read', response.handle)
      body += part.data
      done = part.done
    }

    if (response.status < 200 || response.status >= 300) {
      const err = /** @type {Error & { status?: number }} */ (
        new Error(formatDeepSeekError(response.status, body, locale))
      )
      err.status = response.status
      throw err
    }

    /** @type {{ text?: string; duration_ms?: number; request_id?: string }} */
    let parsed
    try {
      parsed = JSON.parse(body)
    } catch {
      throw new Error(
        t(locale, 'DeepSeek 返回了无法解析的 JSON', 'DeepSeek returned invalid JSON'),
      )
    }

    return {
      text: typeof parsed.text === 'string' ? parsed.text.trim() : '',
      durationMs: typeof parsed.duration_ms === 'number' ? parsed.duration_ms : 0,
      requestId: typeof parsed.request_id === 'string' ? parsed.request_id : '',
    }
  } finally {
    await kettu.call('network.close', handle).catch(() => {})
  }
}

/**
 * @param {Uint8Array} wavBytes
 * @param {string} apiKey
 * @param {number} seq
 * @param {string} locale
 */
async function transcribeWithDeepSeek(wavBytes, apiKey, seq, locale) {
  try {
    return await callDeepSeekAsrOnce(wavBytes, apiKey, seq, locale)
  } catch (err) {
    const status = /** @type {{ status?: number }} */ (err)?.status
    if (status === 429 || status === 503) {
      console.warn(`DeepSeek ASR HTTP ${status} on segment #${seq}; retrying once`)
      await new Promise((resolve) => setTimeout(resolve, 1200))
      return await callDeepSeekAsrOnce(wavBytes, apiKey, seq, locale)
    }
    throw err
  }
}

/**
 * Optionally optimize/clean the transcribed prompt using DeepSeek Chat (`deepseek-chat`)
 * sharing the same DeepSeek API key. Falls back to raw text on any error so speech is never lost.
 * @param {string} rawText
 * @param {string} locale
 * @returns {Promise<{ text: string; polished: boolean }>}
 */
async function maybePolishPrompt(rawText, locale) {
  const trimmed = rawText.trim()
  if (!trimmed) return { text: '', polished: false }

  const cfg = await readSettings()
  if (!cfg.polishWithDeepSeek || !cfg.apiKey) {
    return { text: trimmed, polished: false }
  }

  polishingNow = true
  await Promise.all([
    syncStatusBar(locale, false),
    kettu.call('ui.toast', t(locale, '提示词优化中…', 'Polishing prompt…'), 'info').catch(() => {}),
  ])
  try {
    const systemPrompt = cfg.polishPrompt || DEFAULT_POLISH_SYSTEM_PROMPT
    const res = await kettu.call('network.fetch', DEEPSEEK_CHAT_URL, {
      method: 'POST',
      headers: {
        authorization: `Bearer ${cfg.apiKey}`,
        'content-type': 'application/json',
      },
      body: JSON.stringify({
        model: DEEPSEEK_POLISH_MODEL,
        temperature: 0.2,
        messages: [
          { role: 'system', content: systemPrompt },
          { role: 'user', content: trimmed },
        ],
      }),
      timeoutMs: 25000,
    })

    if (res.status < 200 || res.status >= 300) {
      throw new Error(`HTTP ${res.status}`)
    }
    const parsed = JSON.parse(res.body)
    const content = parsed?.choices?.[0]?.message?.content
    const cleaned = typeof content === 'string' ? content.trim() : ''
    if (!cleaned) {
      return { text: trimmed, polished: false }
    }
    console.info(`DeepSeek polished prompt: ${trimmed.length} -> ${cleaned.length} chars`)
    return { text: cleaned, polished: true }
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err)
    console.warn(`DeepSeek prompt optimization failed (using raw transcript): ${msg}`)
    await kettu.call(
      'ui.toast',
      t(
        locale,
        `DeepSeek 提示词优化失败，已保留原始转写文本（${msg}）`,
        `Prompt optimization failed; kept raw transcript (${msg})`,
      ),
      'warning',
    )
    return { text: trimmed, polished: false }
  } finally {
    polishingNow = false
    await syncStatusBar(locale, false)
  }
}

// ---- Status bar button style updates -----------------------------------------------------------

/**
 * @param {string} text
 * @param {'success' | 'danger' | 'warning'} tone
 * @param {string} locale
 */
function flashStatus(text, tone, locale) {
  if (flashTimer !== null) {
    clearTimeout(flashTimer)
    flashTimer = null
  }
  flashBadge = { text, tone }
  void syncStatusBar(locale)
  flashTimer = setTimeout(() => {
    flashTimer = null
    flashBadge = null
    void syncStatusBar(locale)
  }, 2400)
}

/**
 * @param {string} locale
 * @param {boolean} hasApiKey
 * @returns {import('@kettuai/plugin-api').SlotItem}
 */
function buildToggleItem(locale, hasApiKey) {
  if (activeRun && !activeRun.stopped) {
    if (!activeRun.audioActive) {
      return {
        text: t(locale, '连接麦克风…', 'Starting mic…'),
        detail: t(
          locale,
          '正在等待系统麦克风授权或启动录音，点击可取消',
          'Waiting for microphone permission/stream; click to cancel',
        ),
        tone: 'info',
      }
    }
    const totalMs = Math.max(0, Date.now() - activeRun.startedAt)
    const clock = formatClock(totalMs)
    const wave = activeRun.waveBars.join('')
    const preview = joinSegments(pendingDraftParts)
    const doneSegs = activeRun.segments.filter((s) => s.status === 'submitted' || s.status === 'ready').length
    const statusValue =
      activeRun.submitMode === 'composer'
        ? doneSegs > 0
          ? t(locale, `已转 ${doneSegs} 段`, `${doneSegs} seg`)
          : t(locale, '点话筒结束', 'Mic to stop')
        : t(locale, '点此停止', 'Stop')
    const toggleDetail = preview
      ? preview.slice(-200)
      : activeRun.submitMode === 'composer'
        ? t(
            locale,
            '正在实时分段识别，再点上方小话筒即可停止并将所有文字填入输入框（不自动发送）',
            'Transcribing in segments. Click the composer mic button again to stop and insert into input box.',
          )
        : t(
            locale,
            `正在接收声音（${activeRun.backend}），点击停止录音`,
            `Receiving audio (${activeRun.backend}). Click to stop.`,
          )
    return {
      text: t(
        locale,
        `录音中 ${clock} ${wave}`,
        `Rec ${clock} ${wave}`,
      ),
      value: statusValue,
      detail: toggleDetail,
      tone: 'danger',
      progress: activeRun.levelPct,
    }
  }

  if (polishingNow) {
    return {
      text: t(locale, 'DeepSeek 优化提示词中…', 'Polishing prompt…'),
      tone: 'info',
    }
  }

  if (inFlightCount > 0) {
    return {
      text: t(locale, 'DeepSeek 转写中…', 'Transcribing…'),
      value: t(locale, `${inFlightCount}段`, `${inFlightCount}`),
      tone: 'info',
    }
  }

  if (pendingDraftParts.length > 0) {
    const joined = joinSegments(pendingDraftParts)
    return {
      text: t(locale, '已转写，点麦克风填入输入框', 'Ready · click mic to insert'),
      value: t(locale, `${joined.length}字`, `${joined.length} chars`),
      detail: joined.slice(0, 180),
      tone: 'success',
    }
  }

  if (flashBadge) {
    return {
      text: flashBadge.text,
      tone: flashBadge.tone,
    }
  }

  if (!hasApiKey) {
    return {
      text: t(locale, '语音输入', 'Voice input'),
      value: t(locale, '需配 Key', 'API key'),
      detail: t(
        locale,
        '请先在插件设置中填写独立的 DeepSeek API Key',
        'Configure your dedicated DeepSeek API key in plugin settings',
      ),
      tone: 'warning',
    }
  }

  return {
    text: t(locale, '语音输入', 'Voice input'),
    detail: t(
      locale,
      '点击输入框麦克风图标开始录音，再点一次自动转写并填入输入框',
      'Click the composer mic button to record; click again to insert transcript into the input box',
    ),
    tone: 'neutral',
  }
}

/**
 * Companion button shown ONLY while actively recording to manually split a segment.
 * @param {string} locale
 * @returns {import('@kettuai/plugin-api').SlotItem | null}
 */
function buildSegmentItem(locale) {
  if (activeRun && !activeRun.stopped && activeRun.audioActive) {
    const preview = joinSegments(pendingDraftParts)
    if (preview.length > 0) {
      const shown = preview.length > 36 ? `…${preview.slice(-35)}` : preview
      return {
        text: t(locale, `已识别：${shown}`, `Heard: ${shown}`).slice(0, 80),
        value: inFlightCount > 0 ? t(locale, '转写中…', 'ASR…') : `#${activeRun.nextSeq}`,
        detail: preview.slice(-200),
        tone: 'success',
        icon: 'comment',
      }
    }
    if (polishingNow) {
    return {
      text: t(locale, 'DeepSeek 优化提示词中…', 'Polishing prompt…'),
      tone: 'info',
    }
  }

  if (inFlightCount > 0) {
      return {
        text: t(locale, `第 ${activeRun.nextSeq - 1} 段正在识别…`, `Transcribing #${activeRun.nextSeq - 1}…`),
        tone: 'info',
        icon: 'comment',
      }
    }
    const label =
      activeRun.submitMode === 'composer'
        ? t(locale, '分段转写', 'Split segment')
        : t(locale, '提交本段', 'Submit segment')
    return {
      text: label,
      value: `#${activeRun.nextSeq}`,
      detail: t(
        locale,
        '说话停顿会自动分段并直接在此显示识别结果，也可点击立即切分当前段',
        'Pauses auto-split and display live transcript here; click to split now',
      ),
      tone: 'info',
      icon: 'play',
    }
  }
  return null
}

async function syncStatusBar(locale = lastLocale, refreshSecret = true) {
  if (refreshSecret) {
    try {
      const key = await kettu.call('settings.secret', 'deepseekApiKey')
      hasApiKeyCached = Boolean(key && key.trim())
    } catch {
      hasApiKeyCached = false
    }
  }

  await Promise.all([
    kettu.call('ui.setItem', 'voice-toggle', buildToggleItem(locale, hasApiKeyCached)).catch(() => {}),
    kettu.call('ui.setItem', 'voice-segment', buildSegmentItem(locale)).catch(() => {}),
    kettu.call('views.refresh', { view: 'live-transcript' }).catch(() => {}),
  ])
}

function scheduleTick() {
  clearTick()
  if (!activeRun || activeRun.stopped) return
  tickTimer = setTimeout(async () => {
    tickTimer = null
    if (!activeRun || activeRun.stopped) return
    await syncStatusBar(activeRun.locale)
    scheduleTick()
  }, 1000)
}

function clearTick() {
  if (tickTimer !== null) {
    clearTimeout(tickTimer)
    tickTimer = null
  }
}

// ---- Ordered segmented delivery ----------------------------------------------------------------

/**
 * Collect and consume any buffered draft text (from completed segments of a run or pendingDraftParts).
 * @param {RecordingRun | null} run
 * @returns {string}
 */
function drainComposerDraft(run) {
  /** @type {string[]} */
  const parts = []
  if (pendingDraftParts.length > 0) {
    parts.push(...pendingDraftParts)
    pendingDraftParts = []
  }
  if (run) {
    const ready = run.segments
      .filter((s) => s.status === 'ready' && s.text.trim())
      .sort((a, b) => a.seq - b.seq)
    for (const s of ready) {
      parts.push(s.text)
      s.status = 'submitted'
    }
  }
  return joinSegments(parts)
}

/**
 * Deliver completed segments in exact order (#1, #2, #3...).
 * - In "composer" mode: stores transcribed segments in order into pendingDraftParts (never auto-sends!).
 * - In "segment" mode: sends each segment immediately to the session via sessions.send.
 * - In "stop" mode: sends one merged message via sessions.send after stopping.
 * @param {RecordingRun} run
 */
async function flushOrderedDeliveries(run) {
  if (run.submitMode === 'composer') {
    while (true) {
      const seg = run.segments.find((s) => s.seq === run.nextDeliverySeq)
      if (!seg) break
      if (seg.status === 'transcribing') break

      run.nextDeliverySeq++
      if (seg.status === 'ready' && seg.text.trim()) {
        pendingDraftParts.push(seg.text.trim())
        seg.status = 'submitted'
        console.info(`Buffered segment #${seg.seq} for composer (${seg.text.length} chars)`)
      }
    }
    await syncStatusBar(run.locale)
    return
  }

  if (run.submitMode === 'segment') {
    while (true) {
      const seg = run.segments.find((s) => s.seq === run.nextDeliverySeq)
      if (!seg) break
      if (seg.status === 'transcribing') break

      run.nextDeliverySeq++
      if (seg.status === 'ready' && seg.text.trim()) {
        if (!run.sessionId) {
          pendingDraftParts.push(seg.text.trim())
          seg.status = 'submitted'
          await kettu.call(
            'ui.toast',
            t(
              run.locale,
              `第 ${seg.seq} 段已转写，请点击输入框麦克风图标填入`,
              `Segment #${seg.seq} transcribed; click composer mic button to insert.`,
            ),
            'info',
          )
          continue
        }

        try {
          const { text: finalSegText } = await maybePolishPrompt(seg.text, run.locale)
          const res = await kettu.call('sessions.send', { id: run.sessionId, text: finalSegText })
          seg.status = 'submitted'
          console.info(
            `Submitted segment #${seg.seq} to session ${run.sessionId} (${res.delivered}, ${finalSegText.length} chars)`,
          )
          if (!activeRun || activeRun.stopped) {
            flashStatus(t(run.locale, `已提交第${seg.seq}段`, `Sent #${seg.seq}`), 'success', run.locale)
          }
          await kettu.call(
            'ui.toast',
            t(
              run.locale,
              `第 ${seg.seq} 段已提交：${finalSegText.slice(0, 60)}`,
              `Segment #${seg.seq} sent: ${finalSegText.slice(0, 60)}`,
            ),
            'success',
          )
        } catch (err) {
          const msg = err instanceof Error ? err.message : String(err)
          seg.status = 'failed'
          seg.error = msg
          console.error(`sessions.send failed for segment #${seg.seq}:`, msg)
          await kettu.call(
            'ui.toast',
            t(run.locale, `第 ${seg.seq} 段提交失败：${msg}`, `Segment #${seg.seq} send failed: ${msg}`),
            'danger',
          )
        }
      }
    }
    await syncStatusBar(run.locale)
    return
  }

  if (run.submitMode === 'stop' && run.stopped && !run.stopJoinedSent) {
    if (run.segments.some((s) => s.status === 'transcribing')) return
    run.stopJoinedSent = true

    const ready = run.segments
      .filter((s) => s.status === 'ready' && s.text.trim())
      .sort((a, b) => a.seq - b.seq)
    if (ready.length === 0) {
      await syncStatusBar(run.locale)
      return
    }

    const merged = joinSegments(ready.map((s) => s.text))
    if (!run.sessionId) {
      pendingDraftParts.push(merged)
      for (const s of ready) s.status = 'submitted'
      await syncStatusBar(run.locale)
      return
    }

    try {
      const { text: finalMerged } = await maybePolishPrompt(merged, run.locale)
      const res = await kettu.call('sessions.send', { id: run.sessionId, text: finalMerged })
      for (const s of ready) s.status = 'submitted'
      console.info(
        `Submitted ${ready.length} merged segments to session ${run.sessionId} (${res.delivered}, ${finalMerged.length} chars)`,
      )
      flashStatus(t(run.locale, `已提交 ${ready.length} 段`, `Sent ${ready.length}`), 'success', run.locale)
      await kettu.call(
        'ui.toast',
        t(
          run.locale,
          `已合并提交 ${ready.length} 段语音：${finalMerged.slice(0, 60)}`,
          `Merged and sent ${ready.length} segment(s): ${finalMerged.slice(0, 60)}`,
        ),
        'success',
      )
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err)
      console.error('Merged sessions.send failed:', msg)
      await kettu.call(
        'ui.toast',
        t(run.locale, `合并提交失败：${msg}`, `Merged send failed: ${msg}`),
        'danger',
      )
    }
    await syncStatusBar(run.locale)
  }
}

/**
 * Cut buffered PCM audio into one WAV segment and upload to DeepSeek ASR asynchronously.
 * @param {RecordingRun} run
 * @param {'manual' | 'duration' | 'silence' | 'stop'} reason
 * @returns {Promise<boolean>}
 */
async function cutAndTranscribeSegment(run, reason) {
  if (run.pcmBytes < 2) return false
  const durationMs = Math.round((run.pcmBytes / BYTES_PER_SECOND) * 1000)

  if (reason !== 'manual' && durationMs < MIN_AUTO_SEGMENT_MS && !run.speechDetected) {
    run.chunks = []
    run.pcmBytes = 0
    run.speechDetected = false
    run.silenceMs = 0
    return false
  }

  const chunks = run.chunks
  const totalBytes = run.pcmBytes
  const seq = run.nextSeq++

  run.chunks = []
  run.pcmBytes = 0
  run.speechDetected = false
  run.silenceMs = 0

  const wavBytes = buildWavBytes(chunks, totalBytes, SAMPLE_RATE)
  /** @type {VoiceSegment} */
  const seg = {
    runId: run.runId,
    seq,
    sessionId: run.sessionId,
    durationMs,
    status: 'transcribing',
    text: '',
  }
  run.segments.push(seg)
  inFlightCount++
  console.info(
    `Cut segment #${seq} (${reason}): ${(durationMs / 1000).toFixed(1)}s, ${wavBytes.length} bytes WAV -> DeepSeek ASR`,
  )
  await syncStatusBar(run.locale)

  if (reason === 'manual') {
    await kettu.call(
      'ui.toast',
      t(
        run.locale,
        `已切分第 ${seq} 段（${(durationMs / 1000).toFixed(1)}秒），正在转写…`,
        `Cut segment #${seq} (${(durationMs / 1000).toFixed(1)}s), transcribing…`,
      ),
      'info',
    )
  }

  const task = (async () => {
    try {
      const apiKey = (await kettu.call('settings.secret', 'deepseekApiKey'))?.trim() ?? ''
      if (!apiKey) {
        throw new Error(
          t(
            run.locale,
            '未配置 DeepSeek API Key，请在插件设置中填写',
            'DeepSeek API key is missing. Configure it in plugin settings.',
          ),
        )
      }
      const result = await transcribeWithDeepSeek(wavBytes, apiKey, seq, run.locale)
      console.info(
        `DeepSeek ASR segment #${seq} OK: ${result.text.length} chars (req=${result.requestId || 'n/a'})`,
      )
      if (!result.text) {
        seg.status = 'empty'
        await flushOrderedDeliveries(run)
        return
      }
      seg.text = result.text
      seg.status = 'ready'
      await flushOrderedDeliveries(run)
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err)
      seg.status = 'failed'
      seg.error = msg
      console.error(`DeepSeek ASR segment #${seq} failed:`, msg)
      flashStatus(t(run.locale, '转写失败', 'ASR failed'), 'danger', run.locale)
      await kettu.call('ui.toast', msg, 'danger')
      await flushOrderedDeliveries(run)
    } finally {
      inFlightCount = Math.max(0, inFlightCount - 1)
      await syncStatusBar(run.locale)
    }
  })()

  run.asrTasks.push(task)
  return true
}

// ---- Recording lifecycle -----------------------------------------------------------------------

/**
 * Start segmented microphone recording directly (never opens any view).
 * @param {string | null} sessionId
 * @param {string} locale
 * @param {{ holdForComposer?: boolean }} [options]
 */
async function startRecording(sessionId, locale, options = {}) {
  lastLocale = locale || lastLocale
  flashBadge = null

  const cfg = await readSettings()
  if (!cfg.apiKey) {
    const msg = t(
      locale,
      '请先在插件设置中单独配置 DeepSeek API Key',
      'Configure your dedicated DeepSeek API key in plugin settings first.',
    )
    lastErrorMessage = msg
    console.warn('Start blocked: deepseekApiKey is empty')
    await syncStatusBar(locale)
    return { error: msg }
  }
  lastErrorMessage = null
  lastFinalText = ''
  lastFinalPolished = false

  const platform = await detectPlatform()
  if (platform === 'darwin') {
    const perm = await ensureMacMicPermission(locale)
    if (!perm.ok) {
      lastErrorMessage = perm.error
      console.error('macOS microphone permission denied')
      await syncStatusBar(locale)
      return { error: perm.error }
    }
  }

  const pipeline = await buildRecorderPipeline(platform, cfg.recorder, cfg.inputDevice, locale)
  if (!pipeline.ok) {
    lastErrorMessage = pipeline.error
    console.error('Recorder setup failed:', pipeline.error)
    await syncStatusBar(locale)
    try {
      await openRecorderInstallSession(locale)
      return {
        notice: t(
          locale,
          '未检测到本机录音工具，已为你打开新会话并预填安装指令，按回车即可让智能体自动安装',
          'No local audio recorder found. Opened a prefilled new session — press Enter to let an agent install it.',
        ),
      }
    } catch {
      return { error: pipeline.error }
    }
  }

  let proc
  try {
    proc = await kettu.call('process.start', {
      command: pipeline.command,
      shell: true,
      ...(pipeline.env ? { env: pipeline.env } : {}),
    })
    console.info(
      `Started recorder (pid=${proc.pid}, platform=${platform}, backend=${pipeline.backend}, device=${cfg.inputDevice || 'default'}, mode=${cfg.submitMode}, session=${sessionId || 'none'})`,
    )
  } catch (err) {
    const msg = t(
      locale,
      `无法启动录音进程：${err instanceof Error ? err.message : String(err)}`,
      `Could not start recorder: ${err instanceof Error ? err.message : String(err)}`,
    )
    lastErrorMessage = msg
    console.error('Failed to spawn recorder:', msg)
    await syncStatusBar(locale)
    return { error: msg }
  }

  const holdForComposer = Boolean(options.holdForComposer && cfg.submitMode === 'composer')
  const now = Date.now()
  /** @type {RecordingRun} */
  const run = {
    runId: ++runCounter,
    procId: proc.id,
    sessionId,
    locale,
    backend: pipeline.backend,
    audioActive: false,
    startedAt: now,
    nextSeq: 1,
    chunks: [],
    pcmBytes: 0,
    speechDetected: false,
    anySpeechInRun: false,
    silenceMs: 0,
    runSilenceMs: 0,
    holdForComposer,
    autoFinishSeconds: cfg.autoFinishSeconds,
    maxHoldTimer: null,
    noAudioTimer: null,
    stopping: false,
    stopped: false,
    stdoutBuf: '',
    stderrLines: [],
    submitMode: cfg.submitMode,
    segmentSeconds: cfg.segmentSeconds,
    silenceSplit: cfg.silenceSplit,
    silenceSeconds: cfg.silenceSeconds,
    silenceThreshold: cfg.silenceThreshold,
    nextDeliverySeq: 1,
    stopJoinedSent: false,
    segments: [],
    asrTasks: [],
    finalizeWaiters: [],
    waveBars: new Array(WAVE_LENGTH).fill(WAVE_CHARS[0]),
    levelPct: 4,
    lastWavePushAt: 0,
  }
  run.noAudioTimer = setTimeout(() => {
    if (run.audioActive || run.stopping || run.stopped) return
    const detail = run.stderrLines.join(' ').trim()
    const msg =
      detail ||
      t(
        run.locale,
        '5 秒内未收到麦克风音频流，请检查系统麦克风权限或在插件页切换麦克风设备',
        'No audio frames received within 5s. Check Microphone permission or choose another input device.',
      )
    lastErrorMessage = msg
    console.error('No-audio watchdog triggered:', msg)
    flashStatus(t(run.locale, '未收到音频', 'No audio'), 'danger', run.locale)
    void kettu.call('ui.toast', msg, 'danger').catch(() => {})
    void stopRecording(run.locale)
  }, 5000)
  if (holdForComposer) {
    run.maxHoldTimer = setTimeout(() => {
      if (!run.stopping && !run.stopped) {
        console.info(`Composer hold reached ${MAX_COMPOSER_HOLD_MS}ms safety limit; stopping to insert`)
        void stopRecording(run.locale)
      }
    }, MAX_COMPOSER_HOLD_MS)
  }
  activeRun = run
  hasApiKeyCached = true
  lastRun = activeRun

  await syncStatusBar(locale, false)
  scheduleTick()
  if (cfg.autoOpenPanel) {
    await kettu.call('ui.openView', 'live-transcript').catch(() => {})
  }
  return { run }
}

/**
 * Signal the recorder to stop without blocking.
 * @param {string} locale
 */
async function stopRecording(locale) {
  const run = activeRun
  if (!run) return
  if (run.stopping) return

  run.stopping = true
  clearTick()
  console.info(`Stopping recording (run=${run.runId}, buffered=${run.pcmBytes} bytes)`)
  try {
    await kettu.call('process.kill', { id: run.procId, signal: 'SIGINT' })
  } catch {
    await finalizeRun(run)
  }
  await syncStatusBar(locale)
  return
}

/**
 * Stop recording, wait for recorder exit + all DeepSeek ASR segments of this run to finish,
 * and return the complete joined text (for direct insertion into the composer input box).
 * @param {RecordingRun} run
 * @returns {Promise<string>}
 */
async function stopAndWaitForTranscript(run) {
  if (!run.stopped) {
    const exited = new Promise((resolve) => {
      const timer = setTimeout(() => resolve(undefined), 3000)
      run.finalizeWaiters.push(() => {
        clearTimeout(timer)
        resolve(undefined)
      })
    })
    await stopRecording(run.locale)
    await exited
    if (!run.stopped) {
      await finalizeRun(run)
    }
  }

  // Wait for every in-flight DeepSeek ASR segment of this run to settle (up to 90s).
  if (run.asrTasks.length > 0) {
    const allTasks = Promise.allSettled(run.asrTasks)
    const timeout = new Promise((resolve) => setTimeout(resolve, 90000))
    await Promise.race([allTasks, timeout])
  }

  await flushOrderedDeliveries(run)
  return drainComposerDraft(run)
}

/**
 * Wait until a running recording stops (via auto-silence or statusbar Stop click)
 * and all DeepSeek ASR segments settle, then return the combined text.
 * @param {RecordingRun} run
 * @returns {Promise<string>}
 */
async function waitForRunTranscript(run) {
  if (!run.stopped) {
    await new Promise((resolve) => {
      run.finalizeWaiters.push(() => resolve(undefined))
    })
  }
  if (run.asrTasks.length > 0) {
    const allTasks = Promise.allSettled(run.asrTasks)
    const timeout = new Promise((resolve) => setTimeout(resolve, 60000))
    await Promise.race([allTasks, timeout])
  }
  await flushOrderedDeliveries(run)
  return drainComposerDraft(run)
}

/**
 * @param {RecordingRun} run
 */
async function finalizeRun(run) {
  if (run.stopped) return
  run.stopped = true
  if (run.maxHoldTimer !== null) {
    clearTimeout(run.maxHoldTimer)
    run.maxHoldTimer = null
  }
  if (run.noAudioTimer !== null) {
    clearTimeout(run.noAudioTimer)
    run.noAudioTimer = null
  }
  clearTick()
  if (activeRun && activeRun.runId === run.runId) {
    activeRun = null
  }
  await cutAndTranscribeSegment(run, 'stop')
  await flushOrderedDeliveries(run)
  for (const wake of run.finalizeWaiters.splice(0)) {
    wake()
  }
  await syncStatusBar(run.locale, false)
}

/**
 * @param {RecordingRun} run
 * @param {Uint8Array} bytes
 */
async function handlePcmFrame(run, bytes) {
  if (bytes.length === 0 || run.stopped) return
  if (!run.audioActive) {
    run.audioActive = true
    if (run.noAudioTimer !== null) {
      clearTimeout(run.noAudioTimer)
      run.noAudioTimer = null
    }
    run.startedAt = Date.now()
    console.info(`First PCM audio frame received (${bytes.length} bytes, backend=${run.backend})`)
    await syncStatusBar(run.locale, false)
  }
  run.chunks.push(bytes)
  run.pcmBytes += bytes.length

  const rms = computePcmRms(bytes)
  const { bar, pct } = rmsToWave(rms)
  run.waveBars.push(bar)
  if (run.waveBars.length > WAVE_LENGTH) run.waveBars.shift()
  run.levelPct = pct

  const now = Date.now()
  if (now - run.lastWavePushAt >= WAVE_PUSH_INTERVAL_MS) {
    run.lastWavePushAt = now
    void kettu
      .call('ui.setItem', 'voice-toggle', buildToggleItem(run.locale, true))
      .catch(() => {})
  }

  const frameMs = (bytes.length / BYTES_PER_SECOND) * 1000
  const segmentMs = (run.pcmBytes / BYTES_PER_SECOND) * 1000

  if (
    segmentMs >= run.segmentSeconds * 1000 ||
    run.pcmBytes >= MAX_DEEPSEEK_AUDIO_BYTES - 512 * 1024
  ) {
    await cutAndTranscribeSegment(run, 'duration')
    return
  }

  if (!run.stopping) {
    if (rms >= run.silenceThreshold) {
      run.speechDetected = true
      run.anySpeechInRun = true
      run.silenceMs = 0
      run.runSilenceMs = 0
    } else {
      if (run.speechDetected) {
        run.silenceMs += frameMs
      }
      if (run.anySpeechInRun) {
        run.runSilenceMs += frameMs
      }

      if (
        run.silenceSplit &&
        run.speechDetected &&
        run.silenceMs >= run.silenceSeconds * 1000 &&
        segmentMs >= MIN_AUTO_SEGMENT_MS
      ) {
        await cutAndTranscribeSegment(run, 'silence')
      }

      // Hands-free auto-finish in composer mode: after continuous post-speech silence,
      // stop recording so the open composer.action slot.run immediately inserts text into the input box!
      if (
        run.holdForComposer &&
        run.autoFinishSeconds > 0 &&
        run.anySpeechInRun &&
        run.runSilenceMs >= run.autoFinishSeconds * 1000
      ) {
        console.info(
          `Auto-finishing composer recording after ${(run.runSilenceMs / 1000).toFixed(1)}s silence`,
        )
        await stopRecording(run.locale)
      }
    }
  }
}

// ---- Process output & exit listeners -----------------------------------------------------------

kettu.on('process.output', async ({ id, stream, text }) => {
  const run = activeRun
  if (!run || run.procId !== id) return

  if (stream === 'stderr') {
    const trimmed = text.trim()
    if (trimmed) {
      run.stderrLines.push(trimmed)
      if (run.stderrLines.length > 20) run.stderrLines.shift()
      console.warn('Recorder stderr:', trimmed)
    }
    return
  }

  run.stdoutBuf += text
  let nl = run.stdoutBuf.indexOf('\n')
  while (nl !== -1) {
    const line = run.stdoutBuf.slice(0, nl).trim()
    run.stdoutBuf = run.stdoutBuf.slice(nl + 1)
    if (line.startsWith('READY:')) {
      run.backend = line.slice(6).trim() || run.backend
      console.info(`Recorder ready: ${run.backend}`)
      await syncStatusBar(run.locale)
    } else if (line.startsWith('ACTIVE:')) {
      if (!run.audioActive) {
        run.audioActive = true
        run.startedAt = Date.now()
        console.info(`Microphone stream active (${run.backend})`)
        await syncStatusBar(run.locale)
      }
    } else if (line.startsWith('PCM:')) {
      const bytes = decodeBase64(line.slice(4))
      await handlePcmFrame(run, bytes)
    }
    nl = run.stdoutBuf.indexOf('\n')
  }
})

kettu.on('process.exit', async ({ id, exitCode, signal }) => {
  const run = activeRun
  if (!run || run.procId !== id) return
  console.info(`Recorder exited (code=${exitCode}, signal=${signal || 'none'}, stopping=${run.stopping})`)

  const leftover = run.stdoutBuf.trim()
  run.stdoutBuf = ''
  if (leftover.startsWith('PCM:')) {
    await handlePcmFrame(run, decodeBase64(leftover.slice(4)))
  }

  const failedUnexpectedly = !run.stopping && exitCode !== 0 && exitCode !== null
  if (failedUnexpectedly) {
    const rawErr = run.stderrLines.join(' ').replace(/^ERR:/, '').trim()
    const isPerm = /permission|not authorized|operation not permitted|denied/i.test(rawErr)
    const message = isPerm
      ? t(
          run.locale,
          '未获得麦克风权限：请在「系统设置 → 隐私与安全性 → 麦克风」中允许 Kettu 后重试',
          'Microphone permission denied. Allow Kettu in System Settings → Privacy & Security → Microphone.',
        )
      : rawErr ||
        t(
          run.locale,
          `录音进程异常退出（退出码 ${exitCode}），请确认已安装 ffmpeg 或 sox`,
          `Recorder exited unexpectedly (code ${exitCode}). Ensure ffmpeg or sox is installed.`,
        )
    console.error('Recorder failed:', message)
    lastErrorMessage = message
    flashStatus(t(run.locale, '录音失败', 'Mic error'), 'danger', run.locale)
    await kettu.call('ui.toast', message, 'danger')
  }

  await finalizeRun(run)
})

// ---- Slot listeners (composer mic button + status bar below composer) --------------------------

kettu.on('slot.item', async ({ id, locale }) => {
  lastLocale = locale || lastLocale
  const key = await kettu.call('settings.secret', 'deepseekApiKey').catch(() => null)
  const hasApiKey = Boolean(key && key.trim())

  if (id === 'voice-toggle') {
    return buildToggleItem(locale, hasApiKey)
  }
  if (id === 'voice-segment') {
    return buildSegmentItem(locale)
  }
  return null
})

kettu.on('slot.run', async ({ slot, id, locale, session }) => {
  lastLocale = locale || lastLocale
  console.info(`slot.run: ${slot}/${id} (session=${session?.id || 'none'})`)

  // Primary composer mic button (id: voice-insert):
  // Click 1: starts recording immediately and returns (so the mic button NEVER locks up spinning!).
  //          While speaking, each DeepSeek segment's recognized text displays live right below.
  // Click 2: stops recording on the SAME mic button, waits briefly for final segment (~0.8s),
  //          and inserts all transcribed segments directly into the input box without sending!
  if (slot === 'composer.action' && id === 'voice-insert') {
    if (activeRun && !activeRun.stopped) {
      const run = activeRun
      if (run.submitMode === 'composer') {
        const rawText = await stopAndWaitForTranscript(run)
        if (!rawText) {
          await syncStatusBar(locale, false)
          return {
            notice: t(locale, '未识别到有效语音内容', 'No speech detected in recording'),
          }
        }
        const { text, polished } = await maybePolishPrompt(rawText, locale)
        lastFinalText = text
        lastFinalPolished = polished
        flashStatus(
          polished ? t(locale, '已优化并填入', 'Polished & inserted') : t(locale, '已填入输入框', 'Inserted'),
          'success',
          locale,
        )
        return { insert: text }
      }
      return await stopRecording(locale)
    }

    if (lastRun && lastRun.submitMode === 'composer' && lastRun.asrTasks.length > 0 && inFlightCount > 0) {
      await Promise.race([
        Promise.allSettled(lastRun.asrTasks),
        new Promise((resolve) => setTimeout(resolve, 60000)),
      ])
      await flushOrderedDeliveries(lastRun)
    }

    const pending = drainComposerDraft(lastRun)
    if (pending) {
      const { text, polished } = await maybePolishPrompt(pending, locale)
      lastFinalText = text
      lastFinalPolished = polished
      flashStatus(
        polished ? t(locale, '已优化并填入', 'Polished & inserted') : t(locale, '已填入输入框', 'Inserted'),
        'success',
        locale,
      )
      await syncStatusBar(locale, false)
      return { insert: text }
    }

    const started = await startRecording(session?.id ?? null, locale, { holdForComposer: false })
    if ('error' in started) return started
    return
  }

  // Statusbar item below composer:
  // - While recording (started from mic): clicking immediately stops & auto-inserts into input box!
  // - While idle: starts recording (or hints to insert if drafts exist).
  if (slot === 'statusbar.item' && id === 'voice-toggle') {
    if (activeRun && !activeRun.stopped) {
      return await stopRecording(locale)
    }
    if (pendingDraftParts.length > 0) {
      return {
        notice: t(
          locale,
          '转写已完成，请点击输入框内的小话筒将其填入输入框',
          'Transcript ready — click the mic button inside the input box to insert it.',
        ),
      }
    }
    const started = await startRecording(session?.id ?? null, locale)
    if ('error' in started) return started
    return
  }

  if (slot === 'statusbar.item' && id === 'voice-segment') {
    if (activeRun && !activeRun.stopped) {
      const cut = await cutAndTranscribeSegment(activeRun, 'manual')
      if (!cut) {
        return {
          notice: t(
            locale,
            '当前段尚无有效音频，请继续说话后再切分',
            'No audio captured in the current segment yet.',
          ),
        }
      }
    }
  }
})

// ---- Search actions ----------------------------------------------------------------------------

kettu.on('action.run', async ({ action, locale, context }) => {
  lastLocale = locale || lastLocale
  console.info(`action.run: ${action} (session=${context?.session?.id || 'none'})`)

  if (action === 'toggle-voice') {
    if (activeRun && !activeRun.stopped) {
      return await stopRecording(locale)
    }
    const started = await startRecording(context?.session?.id ?? null, locale)
    if ('error' in started) return started
    return
  }
  if (action === 'submit-segment') {
    if (!activeRun || activeRun.stopped) {
      return {
        error: t(locale, '当前没有进行中的语音录音', 'No active voice recording to segment.'),
      }
    }
    const cut = await cutAndTranscribeSegment(activeRun, 'manual')
    if (!cut) {
      return { notice: t(locale, '当前段尚无音频可切分', 'No audio in current segment yet.') }
    }
  }
  if (action === 'open-panel') {
    return { open: { view: 'live-transcript' } }
  }
  if (action === 'install-recorder') {
    await openRecorderInstallSession(locale)
    return {
      notice: t(
        locale,
        '已打开新会话并预填录音环境安装指令，按回车即可开始安装',
        'Opened a new session with recorder setup instructions — press Enter to run.',
      ),
    }
  }
})

// ---- Persistent live transcript side panel (live-transcript) -----------------------------------

/**
 * @param {VoiceSegment} seg
 * @param {string} locale
 * @returns {import('@kettuai/plugin-api').ViewBadge}
 */
function segmentStatusBadge(seg, locale) {
  if (seg.status === 'transcribing') return { text: t(locale, '转写中', 'Transcribing'), tone: 'info' }
  if (seg.status === 'failed') return { text: t(locale, '失败', 'Failed'), tone: 'danger' }
  if (seg.status === 'empty') return { text: t(locale, '静音', 'Silent'), tone: 'neutral' }
  return { text: t(locale, '已识别', 'Heard'), tone: 'success' }
}

kettu.on('view.data', async ({ view, locale }) => {
  lastLocale = locale || lastLocale

  if (view === 'mic-picker') {
    const cfg = await readSettings()
    const env = await checkRecorderEnvironment()
    const detected = await detectAudioDevices(false)
    /** @type {import('@kettuai/plugin-api').PageBlock[]} */
    const blocks = []
    if (!env.ready) {
      blocks.push(buildMissingRecorderNotice(env.platform, env.missingPython, locale))
    }
    blocks.push(buildMicSelectorForm(locale, cfg.storedDevice, cfg.manualDevice, detected))
    if (detected.error) {
      blocks.push({
        type: 'notice',
        tone: 'warning',
        text: t(
          locale,
          `设备检测提示：${detected.error}`,
          `Device probe note: ${detected.error}`,
        ),
      })
    }
    return { blocks }
  }

  if (view !== 'live-transcript') return
  const cfg = await readSettings()
  const hasKey = Boolean(cfg.apiKey)
  const isRecording = Boolean(activeRun && !activeRun.stopped)
  const liveRun = activeRun ?? lastRun
  const liveParts = joinSegments(pendingDraftParts)

  /** @type {import('@kettuai/plugin-api').PageBlock[]} */
  const blocks = []

  const headerBadge = polishingNow
    ? { text: t(locale, '提示词优化中', 'Polishing'), tone: /** @type {const} */ ('info') }
    : isRecording
      ? { text: t(locale, '录音中', 'Recording'), tone: /** @type {const} */ ('danger') }
      : inFlightCount > 0
        ? { text: t(locale, '转写中', 'Transcribing'), tone: /** @type {const} */ ('info') }
        : hasKey
          ? { text: t(locale, '就绪', 'Ready'), tone: /** @type {const} */ ('success') }
          : { text: t(locale, '需配 Key', 'Key Needed'), tone: /** @type {const} */ ('warning') }

  blocks.push({
    type: 'heading',
    level: 2,
    text: t(locale, 'DeepSeek 语音实时字幕', 'DeepSeek Live Transcript'),
    description: t(
      locale,
      '常驻实时展示每一段语音识别结果；说完再点输入框小话筒，自动填入输入框。',
      'Persistent live multi-line view of recognized voice segments. Click the composer mic again to insert.',
    ),
    badges: [headerBadge],
  })

  if (!hasKey) {
    blocks.push({
      type: 'notice',
      tone: 'warning',
      title: t(locale, '请先配置 DeepSeek API Key', 'DeepSeek API key required'),
      text: t(
        locale,
        '请在插件设置中填写独立的 DeepSeek API Key 后开始录音。',
        'Configure your dedicated DeepSeek API key in plugin settings before recording.',
      ),
    })
  }

  const env = await checkRecorderEnvironment()
  if (!env.ready) {
    blocks.push(buildMissingRecorderNotice(env.platform, env.missingPython, locale))
  }

  if (lastErrorMessage) {
    blocks.push({
      type: 'notice',
      tone: 'danger',
      title: t(locale, '提示', 'Error'),
      text: lastErrorMessage.slice(0, 500),
    })
  }

  if (isRecording && activeRun) {
    const clock = formatClock(Math.max(0, Date.now() - activeRun.startedAt))
    const wave = activeRun.waveBars.join('')
    blocks.push({
      type: 'progress',
      label: activeRun.audioActive
        ? t(locale, `录音中 ${clock} ${wave} · 第 ${activeRun.nextSeq} 段`, `Recording ${clock} ${wave} · #${activeRun.nextSeq}`)
        : t(locale, '正在连接麦克风…', 'Connecting microphone…'),
      note: cfg.polishWithDeepSeek
        ? t(
            locale,
            '说完再点输入框小话筒：自动调用 DeepSeek 优化提示词并填入输入框',
            'Click the composer mic when done to optimize with DeepSeek and insert into input box',
          )
        : t(
            locale,
            '说完再点输入框小话筒：直接将下方全部文字填入输入框（不自动发送）',
            'Click the composer mic when done to insert all text into the input box',
          ),
      tone: 'danger',
      done: activeRun.levelPct,
      total: 100,
    })

    blocks.push({
      type: 'buttons',
      actions: [
        {
          id: 'split-now',
          label: t(locale, '立即切分本段', 'Split segment now'),
          icon: 'play',
        },
        {
          id: 'stop-now',
          label: t(locale, '停止录音', 'Stop recording'),
          icon: 'alert',
          destructive: true,
        },
      ],
    })
  } else if (polishingNow) {
    blocks.push({
      type: 'notice',
      tone: 'info',
      title: t(locale, '提示词优化中…', 'Polishing prompt…'),
      text: t(
        locale,
        '正在调用 DeepSeek 去除语气词并修复分段标点，完成后自动填入输入框。',
        'Cleaning filler words and fixing segmented punctuation with DeepSeek…',
      ),
    })
  }

  if (liveParts) {
    blocks.push({
      type: 'heading',
      level: 3,
      text: t(locale, `实时识别全文（${liveParts.length} 字）`, `Live Transcript (${liveParts.length} chars)`),
    })
    blocks.push({
      type: 'text',
      text: liveParts.slice(0, 19000),
    })
  } else if (lastFinalText) {
    blocks.push({
      type: 'heading',
      level: 3,
      text: lastFinalPolished
        ? t(locale, '最近一次已优化并填入的内容', 'Latest Polished Result (Inserted)')
        : t(locale, '最近一次已填入的内容', 'Latest Transcript (Inserted)'),
    })
    blocks.push({
      type: 'text',
      text: lastFinalText.slice(0, 19000),
    })
  } else if (isRecording) {
    blocks.push({
      type: 'empty',
      icon: 'comment',
      title: t(locale, '正在聆听…', 'Listening…'),
      description: t(
        locale,
        '请开始说话，停顿片刻或点击「立即切分本段」后，转写出的文字会实时显示在这里。',
        'Speak naturally — transcribed segments will appear here in real time.',
      ),
    })
  } else {
    blocks.push({
      type: 'empty',
      icon: 'comment',
      title: t(locale, '等待语音输入', 'Ready for voice input'),
      description: t(
        locale,
        '点击输入框内的小话筒开始说话，每段转写内容都会常驻显示在这里；再点小话筒即可填入输入框。',
        'Click the composer mic button to start recording. Live segments appear here; click mic again to insert.',
      ),
    })
  }

  const segList = liveRun?.segments ?? []
  if (segList.length > 0) {
    blocks.push({
      type: 'list',
      title: t(locale, `分段记录（共 ${segList.length} 段）`, `Segments (${segList.length})`),
      rows: segList
        .slice()
        .reverse()
        .map((seg) => ({
          id: `seg-${seg.runId}-${seg.seq}`,
          title:
            seg.status === 'transcribing'
              ? t(locale, `第 ${seg.seq} 段正在转写…`, `Segment #${seg.seq} transcribing…`)
              : seg.status === 'failed'
                ? t(locale, `第 ${seg.seq} 段失败：${seg.error ?? ''}`, `Segment #${seg.seq} failed: ${seg.error ?? ''}`)
                : seg.status === 'empty'
                  ? t(locale, `第 ${seg.seq} 段（无语音）`, `Segment #${seg.seq} (no speech)`)
                  : seg.text.slice(0, 200),
          subtitle: `#${seg.seq} · ${(seg.durationMs / 1000).toFixed(1)}s`,
          badges: [segmentStatusBadge(seg, locale)],
        })),
    })
  }

  if (!isRecording && (liveParts || lastFinalText || segList.length > 0)) {
    blocks.push({
      type: 'buttons',
      actions: [
        {
          id: 'clear-display',
          label: t(locale, '清空字幕显示', 'Clear display'),
          icon: 'trash',
        },
      ],
    })
  }

  const detected = await detectAudioDevices(false)
  blocks.push({
    type: 'disclosure',
    id: 'mic-disclosure',
    title: t(locale, '切换麦克风设备', 'Switch microphone'),
    note: cfg.inputDevice || t(locale, '系统默认', 'Default'),
    icon: 'settings',
    open: false,
    blocks: [buildMicSelectorForm(locale, cfg.storedDevice, cfg.manualDevice, detected)],
  })

  return { blocks }
})

kettu.on('view.action', async ({ view, action, values, locale }) => {
  if (view !== 'live-transcript' && view !== 'mic-picker') return
  lastLocale = locale || lastLocale

  if (action === 'install-recorder') {
    await openRecorderInstallSession(locale)
    return {
      notice: t(
        locale,
        '已打开新会话并预填安装指令，按回车即可让智能体为你安装录音环境',
        'Opened a prefilled new session — press Enter to let an agent install the recorder.',
      ),
    }
  }

  if (action === 'save-mic') {
    const rawPicked = typeof values?.device === 'string' ? values.device.trim() : ''
    const picked = rawPicked === DEFAULT_MIC_OPTION_VALUE ? '' : rawPicked
    await saveSelectedDevice(picked)
    await Promise.all([
      kettu.call('views.refresh', { view: 'mic-picker' }).catch(() => {}),
      kettu.call('views.refresh', { view: 'live-transcript' }).catch(() => {}),
    ])
    return {
      notice: picked
        ? t(locale, `已切换麦克风为：${picked}`, `Microphone set to: ${picked}`)
        : t(locale, '已恢复使用系统默认麦克风', 'Microphone reset to system default'),
    }
  }

  if (action === 'refresh-mics') {
    const detected = await detectAudioDevices(true)
    await Promise.all([
      kettu.call('views.refresh', { view: 'mic-picker' }).catch(() => {}),
      kettu.call('views.refresh', { view: 'live-transcript' }).catch(() => {}),
    ])
    return {
      notice: t(
        locale,
        `已刷新，检测到 ${detected.devices.length} 个音频输入设备`,
        `Refreshed: found ${detected.devices.length} audio input device(s)`,
      ),
    }
  }

  if (action === 'split-now') {
    if (!activeRun || activeRun.stopped) {
      return { notice: t(locale, '当前未在录音', 'Not recording') }
    }
    const cut = await cutAndTranscribeSegment(activeRun, 'manual')
    if (!cut) return { notice: t(locale, '当前段尚无有效音频', 'No audio in current segment yet') }
    return
  }

  if (action === 'stop-now') {
    await stopRecording(locale)
    return {
      notice: t(
        locale,
        '已停止录音；点一下输入框小话筒即可填入（或直接点小话筒停止一步到位）',
        'Stopped; click the composer mic button to insert (or stop via the mic button directly).',
      ),
    }
  }

  if (action === 'clear-display') {
    pendingDraftParts = []
    lastFinalText = ''
    lastFinalPolished = false
    lastErrorMessage = null
    if (lastRun && lastRun !== activeRun) lastRun = null
    await syncStatusBar(locale, false)
    return
  }
})

// ---- Settings change listener ------------------------------------------------------------------

kettu.on('settings.changed', async () => {
  await syncStatusBar(lastLocale)
})

// Export pure helpers for unit testing.
exports._test = {
  encodeBase64,
  decodeBase64,
  utf8Encode,
  buildWavBytes,
  computePcmRms,
  rmsToWave,
  joinSegments,
  formatClock,
}
