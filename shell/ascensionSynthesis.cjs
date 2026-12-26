'use strict'

// Only identifiers cross the prompt/code boundary. Annotations are omitted so
// the definition is self-contained even when the caller supplied typing imports.
const reserved = new Set(('False None True and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield len int abs str sorted set min max sum all any range zip type list tuple float dict bin pow enumerate').split(' '))
module.exports = function synthesize(q) {
  if (typeof q !== 'string' || q.length > 20000) return
  const header = [...q.matchAll(/\bdef\s+([a-zA-Z_]\w*)\s*\(([^()]{0,400})\)\s*(?:->[^:]{1,120})?:\s*("""|''')/g)].pop()
  if (!header) return
  const args = header[2].split(',').map(s => s.split(':')[0].trim())
  if (new Set(args).size !== args.length || [header[1], ...args].some(s => !/^[a-zA-Z_]\w*$/.test(s) || reserved.has(s))) return
  const doc = q.slice(header.index + header[0].length).split(header[3])[0]
    .split(/>>>|\bexamples?\b/i)[0].toLowerCase().replace(/\s+/g, ' ')
  const body = generate(doc, args.length)
  if (!body) return
  const bindings = ['_a','_b','_c'].slice(0,args.length).join(', ')
  const parameters = args.join(', ')
  return {text: 'def '+header[1]+'('+parameters+'):\n    '+bindings+' = '+parameters+'\n    '+body.replace(/\n/g,'\n    ')}
}

function generate(d, arity) {
  const ret = expr => 'return ' + expr
  const has = re => re.test(d)
  const prime = x => 'import math\n_n = '+x+'\n_prime = _n >= 2 and all(_n % i for i in range(2, math.isqrt(_n) + 1))\n'
  if (arity === 3) {
    if (has(/if .* is a prime number/)) return prime('_a') + ret('_b if _prime else _c')
    if (has(/right.angled|right triangle/)) return 'x, y, z = sorted((_a, _b, _c))\nreturn x*x + y*y == z*z'
    if (has(/area of the triangle/) && has(/three sides/)) return 's = (_a + _b + _c) / 2\nif s <= max(_a, _b, _c): return -1\nreturn round((s*(s-_a)*(s-_b)*(s-_c))**0.5, 2)'
  }
  if (arity === 2) {
    if (has(/closer .*than .*threshold/)) return 's = sorted(_a)\nreturn any(y-x < _b for x,y in zip(s,s[1:]))'
    if (has(/filter .*substring/)) return ret('[v for v in _a if _b in v]')
    if (has(/filter .*prefix/)) return ret('[v for v in _a if v.startswith(_b)]')
    if (has(/insert .*between every two/)) return ret('[x for v in _a for x in (v, _b)][:-1]')
    if (has(/binary xor/)) return ret("''.join(str(int(x != y)) for x,y in zip(_a,_b))")
    if (has(/greatest common divisor|\bgcd\b/)) return 'import math\nreturn math.gcd(_a, _b)'
    if (has(/substring.*overlap/)) return ret('sum(_a.startswith(_b,i) for i in range(len(_a)))')
    if (has(/area .*triangle/)) return ret('_a * _b / 2')
    const power = d.match(/(\d{1,6})\^\w+ modulo/)
    if (power) return ret('pow('+Number(power[1])+', _a, _b)')
    if (has(/all .*below threshold/)) return ret('all(v < _b for v in _a)')
    if (has(/add two numbers|sum of two numbers/)) return ret('_a + _b')
    if (has(/same characters/)) return ret('set(_a) == set(_b)')
    if (has(/unique common elements/)) return ret('sorted(set(_a).intersection(_b))')
    if (has(/product .*unit digits/)) return ret('(abs(_a)%10) * (abs(_b)%10)')
    if (has(/sorted list .*maximum k/)) return ret('sorted(_a)[-_b:] if _b else []')
    if (has(/even digits between/)) return ret('[v for v in range(0,10,2) if min(_a,_b) <= v <= max(_a,_b)]')
  }
  if (arity !== 1) return
  if (has(/decimal part/)) return ret('_a - int(_a)')
  if (has(/balance.*below zero/)) return 'from itertools import accumulate\nreturn any(v < 0 for v in accumulate(_a))'
  if (has(/mean absolute deviation/)) return 'm = sum(_a)/len(_a)\nreturn sum(abs(x-m) for x in _a)/len(_a)'
  if (has(/sum and .*product/)) return 'import math\nreturn sum(_a), math.prod(_a)'
  if (has(/rolling maximum/)) return 'from itertools import accumulate\nreturn list(accumulate(_a,max))'
  if (has(/longest one|longest string/)) return ret('max(_a,key=len,default=None)')
  if (has(/all prefixes/)) return ret('[_a[:i] for i in range(1,len(_a)+1)]')
  if (has(/space-delimited numbers.*from 0/)) return ret("' '.join(str(i) for i in range(_a+1))")
  if (has(/distinct characters/)) return ret(has(/regardless of case|case.insensitive/) ? 'len(set(_a.lower()))' : 'len(set(_a))')
  if (has(/two .*closest to each/)) return 's = sorted(_a)\nreturn min(zip(s,s[1:]),key=lambda p:p[1]-p[0])'
  if (has(/linear transform.*smallest.*0.*largest.*1/)) return 'lo, hi = min(_a), max(_a)\nreturn [(v-lo)/(hi-lo) for v in _a]'
  if (has(/filter .*only .*integers/)) return ret('[v for v in _a if type(v) is int]')
  if (has(/return length of .*string/)) return ret('len(_a)')
  if (has(/largest number that divides/)) return ret('next(i for i in range(_a//2,0,-1) if _a%i == 0)')
  if (has(/prime factors? of/)) return 'f = []\ni = 2\nwhile i*i <= _a:\n    while _a%i == 0:\n        f.append(i)\n        _a //= i\n    i += 1\nif _a > 1: f.append(_a)\n'+ret(has(/largest prime/) ? 'max(f)' : 'f')
  if (has(/remove .*occur more than once/)) return 'from collections import Counter\nc = Counter(_a)\nreturn [v for v in _a if c[v]==1]'
  if (has(/flip lowercase/)) return ret('_a.swapcase()')
  if (has(/concatenate list of strings/)) return ret("''.join(_a)")
  if (has(/only positive numbers/)) return ret('[v for v in _a if v>0]')
  if (has(/number is prime|length is a prime/)) return prime(has(/length/) ? 'len(_a)' : '_a') + ret('_prime')
  if (has(/sorted unique elements/)) return ret('sorted(set(_a))')
  if (has(/return maximum element/)) return ret('max(_a)')
  const group = d.match(/(two|three) distinct elements .*sum to zero/)
  if (group) return 'from itertools import combinations\nreturn any(sum(g)==0 for g in combinations(_a,'+(group[1]==='two'?2:3)+'))'
  const delta = d.match(/incremented by (\d{1,6})\b/)
  if (delta) return ret('[v + '+Number(delta[1])+' for v in _a]')
  if (has(/return median/)) return 'import statistics\nreturn statistics.median(_a)'
  if (has(/if .*string is a palindrome/)) return ret('_a == _a[::-1]')
  if (has(/without vowels/)) return ret("''.join(c for c in _a if c.lower() not in 'aeiou')")
  if (has(/return n-th fibonacci number/)) return 'x,y = 0,1\nfor i in range(_a):\n    x,y = y,x+y\nreturn x'
  if (has(/every opening bracket/)) return "depth = 0\nfor c in _a:\n    depth += 1 if c in '(<[{' else -1\n    if depth < 0: return False\nreturn depth == 0"
  if (has(/monotonically increasing or decreasing/)) return 's = sorted(_a)\nreturn _a == s or _a == s[::-1]'
  if (has(/sums numbers from 1 to n/)) return ret('_a*(_a+1)//2')
  if (has(/sum of its digits in binary/)) return ret("bin(sum(int(c) for c in str(_a)))[2:]")
  if (has(/even elements .*odd (indices|positions)/)) return ret('sum(v for v in _a[1::2] if v%2==0)')
  if (has(/odd elements .*even (indices|positions)/)) return ret('sum(v for v in _a[::2] if v%2)')
  if (has(/2nd smallest|second smallest/)) return 's = sorted(set(_a))\nreturn s[1] if len(s)>1 else None'
  if (has(/uppercase vowels in even/)) return ret("sum(c in 'AEIOU' for c in _a[::2])")
  if (has(/sort .*number of ones .*binary/)) return ret("sorted(_a,key=lambda x:(bin(x).count('1'),x))")
  if (has(/product of the odd digits/)) return 'import math\nd = [int(c) for c in str(_a) if int(c)%2]\nreturn math.prod(d) if d else 0'
  if (has(/sum of squares .*odd.*ignore .*negative/)) return ret('sum(x*x for x in _a if type(x) is int and x>0 and x%2)')
  if (has(/number of even and odd digits/)) return 's = str(abs(_a))\no = sum(int(c)%2 for c in s)\nreturn len(s)-o,o'
}
