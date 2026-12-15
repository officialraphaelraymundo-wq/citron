module Citron
  # Board-wide VRAM counters of the largest AMD GPU (amdgpu sysfs).
  module VRAM
    # Measured RX 9070 XT allocations beyond the graph arenas: command
    # buffers, pipelines and descriptor pools (about 26 MiB).
    DRIVER_BYTES = 32 * 1024**2

    def self.counters(root = '/sys/class/drm')
      cards = Dir.glob(File.join(root, 'card*/device')).select do |dir|
        File.basename(File.dirname(dir)).match?(/\Acard\d+\z/) && File.file?(File.join(dir, 'vendor')) &&
          File.read(File.join(dir, 'vendor')).strip == '0x1002' && File.file?(File.join(dir, 'mem_info_vram_total'))
      end
      dir = cards.max_by { |d| Integer(File.read(File.join(d, 'mem_info_vram_total'))) }
      dir && %w[used total].to_h { |k| [k.to_sym, Integer(File.read(File.join(dir, "mem_info_vram_#{k}")))] }
    rescue SystemCallError, ArgumentError
      nil
    end

    # Warn before the upload when the graphs exceed the VRAM other programs
    # leave free. The driver then moves buffers to system RAM, and decode
    # becomes about ten times slower without an error.
    def self.check(graphs, counters = self.counters)
      return unless counters
      needed = graphs.sum(&:resident_arena_bytes) + graphs.first.workspace_bytes.to_i + DRIVER_BYTES
      free = counters[:total] - counters[:used]
      return if needed <= free
      mib = 1024**2
      warn format('citron: warning: the model needs %d MiB of VRAM, but other programs leave %d MiB free. ' \
                  'Decode slows down sharply when VRAM overflows. Reduce --context-size or close programs that use the GPU.',
                  needed / mib, free / mib)
    end
  end
end
