require 'minitest/autorun'
require 'fileutils'
require 'tmpdir'
require_relative '../lib/citron/vram'

class VRAMTest < Minitest::Test
  Graph = Struct.new(:resident_arena_bytes, :workspace_bytes)
  MIB = 1024**2

  def card(root, name, vendor, total, used)
    dir = File.join(root, name, 'device')
    FileUtils.mkdir_p(dir)
    File.write(File.join(dir, 'vendor'), "#{vendor}\n")
    File.write(File.join(dir, 'mem_info_vram_total'), "#{total}\n")
    File.write(File.join(dir, 'mem_info_vram_used'), "#{used}\n")
  end

  def test_counters_use_the_largest_amd_card
    Dir.mktmpdir do |root|
      card(root, 'card0', '0x1002', 512*MIB, 100*MIB)
      card(root, 'card1', '0x1002', 16304*MIB, 1100*MIB)
      card(root, 'card2', '0x10de', 24576*MIB, 0)
      card(root, 'card1-DP-1', '0x1002', 32768*MIB, 0)
      assert_equal({used: 1100*MIB, total: 16304*MIB}, Citron::VRAM.counters(root))
    end
    Dir.mktmpdir { |root| assert_nil Citron::VRAM.counters(root) }
  end

  def test_check_warns_when_the_graphs_exceed_free_vram
    # Arenas, one shared workspace and the driver allowance: 15169 MiB.
    graphs = [Graph.new(14000*MIB, 137*MIB), Graph.new(1000*MIB, 137*MIB)]
    assert_output(nil, '') { Citron::VRAM.check(graphs, {used: 1100*MIB, total: 16304*MIB}) }
    assert_output(nil, /needs 15169 MiB of VRAM, but other programs leave 15104 MiB free/) do
      Citron::VRAM.check(graphs, {used: 1200*MIB, total: 16304*MIB})
    end
    assert_output(nil, '') { Citron::VRAM.check(graphs, nil) }
  end
end
