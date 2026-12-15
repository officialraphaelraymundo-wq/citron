require 'minitest/autorun'
require_relative '../lib/citron/prompt_cache'

class PromptCacheTest < Minitest::Test
  # Model the distinction between position-indexed attention rows and recurrent
  # state, which can rewind only to a saved boundary.
  class Target
    attr_reader :tokens
    def initialize
      @tokens, @rows = [], []
    end
    def position = @tokens.size
    def state_bytes = 16
    def kv_bytes(n) = 8*n
    def snapshot = position
    def rewind(n,state)
      raise 'wrong checkpoint' unless (state || 0) == n
      @tokens.slice!(n..)
      raise 'wrong attention rows' unless @rows.first(n) == @tokens
    end
    def prefetch(ids) = nil
    def prefill(ids)
      n = position
      @rows[n,ids.size] = ids
      @tokens.concat(ids)
      yield n,ids.size
    end
    # One candidate: sampling returns the input token.
    def step(id)
      @rows[position] = id
      @tokens << id
      [id,0.0].pack('L<e')
    end
    def transfer_kv(n, data=nil)
      if data
        @rows = data.first(n)
      else
        @rows.first(n)
      end
    end
  end

  def setup
    @sampling = Citron::Sampling.new
  end

  def with_cache(sessions: 4, ram_mib: 8192)
    cache = Citron::PromptCache.new(nil,nil,32768,sessions:sessions,ram_mib:ram_mib)
    open = ->(*, **, &ready) { ready.call(Target.new) }
    Citron::Qwen4Verifier.stub(:open, open) { yield cache }
  ensure
    cache.close
  end

  def warm(cache, ids, key=nil, reuse:true)
    cache.generate(ids,0,sampling:@sampling,seed:1,reuse:reuse,key:key)
    cache.cached_tokens
  end

  def test_four_sessions_restore_exact_rows_and_evict_the_least_recently_used
    with_cache do |cache|
      %w[A B C D].each { |k| assert_equal 0,warm(cache,[1,k,3],k) }
      assert_equal 2,warm(cache,[1,'A',9],'A')
      assert_equal 0,warm(cache,[1,'E',3],'E')
      assert_equal 2,warm(cache,[1,'C',3],'C')
      assert_equal 0,warm(cache,[1,'B',3],'B')
    end
  end

  def test_branch_uses_valid_checkpoint_and_discards_abandoned_suffix
    with_cache do |cache|
      ids = (0...17000).to_a
      assert_equal 0,warm(cache,ids)
      edit = ids.dup
      edit[12000] = -1
      assert_equal 8192,warm(cache,edit)
      assert_equal edit.size-1,warm(cache,edit)
      assert_equal 0,warm(cache,edit,reuse:false)
    end
  end

  def test_zero_host_budget_retains_only_live_state
    with_cache(ram_mib:0) do |cache|
      assert_equal 0,warm(cache,[1,2,3],'A')
      assert_equal 2,warm(cache,[1,2,3,4],'A')
      assert_equal 0,warm(cache,[1,2,3],'B')
      assert_equal 0,warm(cache,[1,2,3],'A')
    end
  end

  def test_parked_sessions_share_one_host_budget
    with_cache(ram_mib:1) do |cache|
      ids = Array.new(27000,7)
      %w[A B C D].each { |key| assert_equal 0,warm(cache,ids,key) }
      assert_equal ids.size-1,warm(cache,ids,'C')
      assert_equal 0,warm(cache,ids,'A')
    end
  end

  def test_automatic_restore_and_model_graph_change
    with_cache do |cache|
      assert_equal 0,warm(cache,[1,2,3,4])
      assert_equal 0,warm(cache,[5,6,7,8])
      assert_equal 3,warm(cache,[1,2,3,9])
      @sampling = Citron::Sampling.new(temperature:0.5,top_k:40)
      assert_equal 3,warm(cache,[1,2,3,4])
    end
  end

  def with_counted_opens
    opens = []
    cache = Citron::PromptCache.new(nil,nil,32768)
    open = lambda do |*, candidates:, **, &ready|
      opens << candidates
      ready.call(Target.new)
    end
    Citron::Qwen4Verifier.stub(:open, open) { yield cache, opens }
  ensure
    cache&.close
  end

  def test_greedy_and_smaller_top_k_share_the_resident_head
    with_counted_opens do |cache, opens|
      warm(cache,[1,2,3])
      @sampling = Citron::Sampling.new(temperature:0)
      warm(cache,[1,2,3,4])
      @sampling = Citron::Sampling.new(temperature:0.5,top_k:4)
      assert_equal 3,warm(cache,[1,2,3,4,5])
      assert_equal [20],opens
      @sampling = Citron::Sampling.new(top_k:40)
      warm(cache,[1,2,3,4,5,6])
      @sampling = Citron::Sampling.new(temperature:0)
      warm(cache,[1,2,3,4,5,6,7])
      assert_equal [20,40],opens
    end
  end

  def test_quantized_kv_cache_reaches_the_graph
    formats = []
    cache = Citron::PromptCache.new(nil,nil,32768,kv_cache:{k: :q4, v: :q4})
    open = lambda do |*, kv_cache:, **, &ready|
      formats << kv_cache
      ready.call(Target.new)
    end
    Citron::Qwen4Verifier.stub(:open, open) { warm(cache,[1,2,3]) }
    assert_equal [{k: :q4, v: :q4}],formats
  ensure
    cache&.close
  end

  def test_kv_cache_formats
    assert_equal({k: :q8, v: :q8},Citron::Qwen4.kv_cache_format)
    assert_equal({k: :q8, v: :q4},Citron::Qwen4.kv_cache_format(v: 'q4'))
    # Values carry less attention error than keys; no build reads Q4 keys with Q8 values.
    assert_raises(ArgumentError) { Citron::Qwen4.kv_cache_format(k: :q4) }
    assert_raises(ArgumentError) { Citron::Qwen4.kv_cache_format(v: :q2) }
    assert_raises(ArgumentError) { Citron::PromptCache.new(nil,nil,32768,draft:'draft.gguf',kv_cache:{v: :q4}) }
  end

  def test_closed_client_keeps_the_resident_sequence
    with_counted_opens do |cache, opens|
      Citron::Vocab.stub(:eog?, false) do
        assert_raises(Errno::EPIPE) do
          cache.generate([1,2,3],4,sampling:@sampling,seed:1,reuse:true,key:'A') { raise Errno::EPIPE }
        end
        assert_equal 3,warm(cache,[1,2,3,4],'A')
        assert_equal 1,opens.size
      end
    end
  end
end
