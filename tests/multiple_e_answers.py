"""Hand-written answers to MultiPL-E's HumanEval_0 (has_close_elements), written the way a
chat model answers: a fenced block with the whole function, sometimes with imports or a
main function around it. Used by tests/test_multiple_e.py."""

GOOD = {
    "rs": """Here is the function:

```rust
use std::f64;

fn has_close_elements(numbers: Vec<f64>, threshold: f64) -> bool {
    for i in 0..numbers.len() {
        for j in (i + 1)..numbers.len() {
            if (numbers[i] - numbers[j]).abs() < threshold {
                return true;
            }
        }
    }
    false
}

fn main() {
    println!("{}", has_close_elements(vec![1.0, 2.0], 0.5));
}
```""",
    "go": """```go
package main

import (
    "fmt"
    "math"
)

// has_close_elements reports whether two numbers are closer than threshold.
func has_close_elements(numbers []float64, threshold float64) bool {
    for i := 0; i < len(numbers); i++ {
        for j := i + 1; j < len(numbers); j++ {
            if math.Abs(numbers[i]-numbers[j]) < threshold {
                return true
            }
        }
    }
    return false
}

func main() {
    fmt.Println(has_close_elements([]float64{1, 2}, 0.5))
}
```""",
    "js": """```javascript
function has_close_elements(numbers, threshold) {
  for (let i = 0; i < numbers.length; i++) {
    for (let j = i + 1; j < numbers.length; j++) {
      if (Math.abs(numbers[i] - numbers[j]) < threshold) {
        return true;
      }
    }
  }
  return false;
}

module.exports = { has_close_elements };
```""",
    "ts": """```typescript
function has_close_elements(numbers: number[], threshold: number): boolean {
    for (let i = 0; i < numbers.length; i++) {
        for (let j = i + 1; j < numbers.length; j++) {
            if (Math.abs(numbers[i] - numbers[j]) < threshold) {
                return true;
            }
        }
    }
    return false;
}
```""",
    "cpp": """```cpp
#include <vector>
#include <cmath>

bool has_close_elements(std::vector<float> numbers, float threshold) {
    for (size_t i = 0; i < numbers.size(); i++) {
        for (size_t j = i + 1; j < numbers.size(); j++) {
            if (std::fabs(numbers[i] - numbers[j]) < threshold) {
                return true;
            }
        }
    }
    return false;
}
```""",
    "java": """```java
import java.util.*;

class Problem {
    public static boolean hasCloseElements(ArrayList<Float> numbers, float threshold) {
        for (int i = 0; i < numbers.size(); i++) {
            for (int j = i + 1; j < numbers.size(); j++) {
                if (Math.abs(numbers.get(i) - numbers.get(j)) < threshold) {
                    return true;
                }
            }
        }
        return false;
    }
}
```""",
    "rb": """```ruby
def has_close_elements(numbers, threshold)
  numbers.each_with_index do |a, i|
    numbers.each_with_index do |b, j|
      next if i == j

      return true if (a - b).abs < threshold
    end
  end
  false
end
```""",
    "php": """```php
<?php
function has_close_elements($numbers, $threshold) {
    $n = count($numbers);
    for ($i = 0; $i < $n; $i++) {
        for ($j = $i + 1; $j < $n; $j++) {
            if (abs($numbers[$i] - $numbers[$j]) < $threshold) {
                return true;
            }
        }
    }
    return false;
}
?>
```""",
    "sh": """```bash
has_close_elements() {
    echo "$1" | awk -v t="$2" '{
        for (i = 1; i <= NF; i++) for (j = i + 1; j <= NF; j++) {
            d = $i - $j; if (d < 0) d = -d
            if (d < t) { print "true"; exit }
        }
        print "false"
    }'
}
```""",
}

# Always "no close pair": compiles, but fails the tests.
BAD = {
    "rs": "```rust\nfn has_close_elements(numbers: Vec<f64>, threshold: f64) -> bool {\n    false\n}\n```",
    "go": "```go\nfunc has_close_elements(numbers []float64, threshold float64) bool {\n    return false\n}\n```",
    "js": "```javascript\nfunction has_close_elements(numbers, threshold) {\n  return false;\n}\n```",
    "ts": "```typescript\nfunction has_close_elements(numbers: number[], threshold: number): boolean {\n    return false;\n}\n```",
    "cpp": "```cpp\nbool has_close_elements(std::vector<float> numbers, float threshold) {\n    return false;\n}\n```",
    "java": "```java\nclass Problem {\n    public static boolean hasCloseElements(ArrayList<Float> numbers, float threshold) {\n"
            "        return false;\n    }\n}\n```",
    "rb": "```ruby\ndef has_close_elements(numbers, threshold)\n  false\nend\n```",
    "php": "```php\n<?php\nfunction has_close_elements($numbers, $threshold) {\n    return false;\n}\n```",
    "sh": "```bash\nhas_close_elements() {\n    echo \"false\"\n}\n```",
}
