// Package prefix caches the KV blocks of token prefixes, so that a prompt which
// starts like an earlier one can share its blocks instead of recomputing them.
//
// The cache is a tree of full blocks. A node is found by its parent and the
// exact tokens of its block, so a match implies that the whole prefix up to it
// matches; there is no hash collision to verify.
package prefix

import (
	"container/list"
	"encoding/binary"

	"github.com/prakartii/Slipstream/internal/kv"
)

// Cache holds one reference on each cached block of a pool. Like the pool, it
// belongs to one goroutine.
type Cache struct {
	pool *kv.BlockPool
	root node
	// lru is ordered from most to least recently used. A node is always used
	// after its descendants, so eviction meets leaves first.
	lru       *list.List
	evictions int64
}

type node struct {
	parent   *node
	key      string // the block's tokens, encoded
	block    kv.BlockID
	children map[string]*node
	elem     *list.Element
}

// New returns an empty cache over pool.
func New(pool *kv.BlockPool) *Cache {
	return &Cache{pool: pool, lru: list.New()}
}

func encode(tokens []int) string {
	b := make([]byte, 4*len(tokens))
	for i, t := range tokens {
		binary.LittleEndian.PutUint32(b[4*i:], uint32(t))
	}
	return string(b)
}

// Len is the number of blocks cached.
func (c *Cache) Len() int { return c.lru.Len() }

// Evictions counts the blocks evicted so far.
func (c *Cache) Evictions() int64 { return c.evictions }

// Blocks lists the cached blocks, one per reference held.
func (c *Cache) Blocks() []kv.BlockID {
	out := make([]kv.BlockID, 0, c.lru.Len())
	for e := c.lru.Front(); e != nil; e = e.Next() {
		out = append(out, e.Value.(*node).block)
	}
	return out
}

// touch marks a path as used, the deepest node first.
func (c *Cache) touch(n *node) {
	for ; n != &c.root; n = n.parent {
		c.lru.MoveToFront(n.elem)
	}
}

// Lookup returns the blocks of the longest cached prefix of tokens, in order.
// It takes no references: the caller does, typically with kv.NewSharedTable,
// before anything can be evicted.
func (c *Cache) Lookup(tokens []int) []kv.BlockID {
	size := c.pool.Config().BlockSize
	var blocks []kv.BlockID
	at := &c.root
	for lo := 0; lo+size <= len(tokens); lo += size {
		next, ok := at.children[encode(tokens[lo:lo+size])]
		if !ok {
			break
		}
		at = next
		blocks = append(blocks, at.block)
	}
	c.touch(at)
	return blocks
}

// Insert records the full blocks of a table whose positions hold the keys and
// values of tokens (of which there must be at least table.Len()). Where the
// cache already has a block for a prefix, the table adopts it and its own copy
// is released. That keeps every block of a cached path referenced by the table
// that added to the path, so no block can be left both unused and unevictable.
func (c *Cache) Insert(tokens []int, table *kv.Table) {
	size := c.pool.Config().BlockSize
	at := &c.root
	for i := 0; (i+1)*size <= table.Len(); i++ {
		key := encode(tokens[i*size : (i+1)*size])
		next, ok := at.children[key]
		if ok {
			table.Adopt(i, next.block)
		} else {
			next = &node{parent: at, key: key, block: table.Blocks()[i]}
			c.pool.Retain(next.block)
			next.elem = c.lru.PushFront(next)
			if at.children == nil {
				at.children = map[string]*node{}
			}
			at.children[key] = next
		}
		at = next
	}
	c.touch(at)
}

// Evictable is the number of cached blocks that no sequence is using, and so
// could be freed.
func (c *Cache) Evictable() int {
	n := 0
	for e := c.lru.Front(); e != nil; e = e.Next() {
		if c.pool.Refs(e.Value.(*node).block) == 1 {
			n++
		}
	}
	return n
}

// Evict frees up to n blocks that no sequence is using, least recently used
// first, and reports how many it freed. Only leaves are removed.
func (c *Cache) Evict(n int) int {
	freed := 0
	for e := c.lru.Back(); e != nil && freed < n; {
		prev := e.Prev()
		nd := e.Value.(*node)
		if len(nd.children) == 0 && c.pool.Refs(nd.block) == 1 {
			delete(nd.parent.children, nd.key)
			c.lru.Remove(e)
			c.pool.Release(nd.block)
			c.evictions++
			freed++
		}
		e = prev
	}
	return freed
}

// Clear drops every entry, releasing the cache's references.
func (c *Cache) Clear() {
	for e := c.lru.Front(); e != nil; e = e.Next() {
		c.pool.Release(e.Value.(*node).block)
	}
	c.lru.Init()
	c.root = node{}
}
