import '@kettuai/plugin-api'

declare module '@kettuai/plugin-api' {
  interface KettuSettings {
    polishWithDeepSeek: boolean
    polishPrompt: string
    autoOpenPanel: boolean
    submitMode: 'composer' | 'segment' | 'stop'
    segmentSeconds: number | null
    silenceSplit: boolean
    silenceSeconds: number | null
    autoFinishSeconds: number | null
    silenceThreshold: number | null
    recorder: 'auto' | 'ffmpeg' | 'sox' | 'arecord'
    inputDevice: string
  }
}
