// Sum of gcd(i, m) for i = 1 .. n, with Euclid's algorithm.
func main(n, m) {
    var total = 0;
    var i = 1;
    var a = 0;
    var b = 0;
    var r = 0;
    while (i <= n) {
        a = i;
        b = m;
        while (b != 0) {
            r = a % b;
            a = b;
            b = r;
        }
        total = total + a;
        i = i + 1;
    }
    print(total);
    return total;
}
