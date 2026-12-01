// Number of primes below n, by trial division.
func main(n) {
    var count = 0;
    var p = 2;
    var d = 0;
    var prime = 0;
    while (p < n) {
        prime = 1;
        d = 2;
        while (d * d <= p) {
            if (p % d == 0) {
                prime = 0;
                break;
            }
            d = d + 1;
        }
        if (prime) {
            count = count + 1;
        }
        p = p + 1;
    }
    print(count);
    return count;
}
