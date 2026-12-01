// The n-th Fibonacci number modulo 1,000,000,007, computed iteratively.
func main(n) {
    var a = 0;
    var b = 1;
    var t = 0;
    var i = 0;
    while (i < n) {
        t = (a + b) % 1000000007;
        a = b;
        b = t;
        i = i + 1;
    }
    print(a);
    return a;
}
