import { useState, useEffect } from 'react'

export function useReplayClock(
  start: number,
  end: number
) {
  const [timestamp, setTimestamp] = useState(start)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(60)

  useEffect(() => {
    if (!playing || end <= start) return

    let previousTime = performance.now()

    const timer = window.setInterval(() => {
      const now = performance.now()
      const elapsed = (now - previousTime) / 1000

      previousTime = now

      setTimestamp(current =>
        Math.min(current + elapsed * speed, end)
      )
    }, 100)

    return () => window.clearInterval(timer)
  }, [playing, speed, start, end])

  useEffect(() => {
    if (timestamp >= end) {
      setPlaying(false)
    }
  }, [timestamp, end])

  function play() {
    if (timestamp >= end) {
      setTimestamp(start)
    }

    setPlaying(true)
  }

  function pause() {
    setPlaying(false)
  }

  function reset() {
    setPlaying(false)
    setTimestamp(start)
  }

  function seek(value: number) {
    setTimestamp(Math.max(start, Math.min(value, end)))
  }

  return {
    timestamp,
    playing,
    speed,
    setSpeed,
    play,
    pause,
    reset,
    seek,
  }
}