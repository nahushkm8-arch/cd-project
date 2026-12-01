// Evaluate p(x) = 3x^3 - 5x^2 + 7x - 11 (Horner's rule) on a grid of
// n x n points x = i - j, and count the values that are positive and
// divisible by 3.  Uses && in the inner loop.
func main(n) {
    var i = 0;
    var j = 0;
    var x = 0;
    var p = 0;
    var count = 0;
    var sum = 0;
    while (i < n) {
        j = 0;
        while (j < n) {
            x = i - j;
            p = ((3 * x - 5) * x + 7) * x - 11;
            if (p > 0 && p % 3 == 0) {
                count = count + 1;
            }
            sum = (sum + p) % 1000003;
            j = j + 1;
        }
        i = i + 1;
    }
    print(sum);
    print(count);
    return count;
}
