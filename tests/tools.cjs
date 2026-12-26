'use strict'
const assert = require('node:assert/strict')
const synth = require('../shell/ascensionSynthesis.cjs')
const calculate = require('../shell/ascensionArithmetic.cjs')
async function test() {
  const result = synth('def check(word):\n    """Return true if a string is a palindrome."""')
  assert.match(result.text, /_a\[::-1\]/)
  assert.equal(synth('just a line'), undefined)
  const result2 = await calculate('2 + 3 * 4',async query => {
    assert.equal(query, '/calc 2 3 4 * +')
    return 'Result: 14'
  })
  assert.match(result2.text, /14$/)
  assert.equal(await calculate('2 + 3', async ()=>'Result: 1'), undefined)
  console.log('Passed template and arithmetic checks')
}
test().catch(e=>{console.error(e);process.exitCode=1})
