// Total number of Collatz steps for every start value 1 .. n.
func main(n) {
    var total = 0;
    var i = 1;
    var x = 0;
    while (i <= n) {
        x = i;
        while (x != 1) {
            if (x % 2 == 0) {
                x = x / 2;
            } else {
                x = 3 * x + 1;
            }
            total = total + 1;
        }
        i = i + 1;
    }
    print(total);
    return total;
}
