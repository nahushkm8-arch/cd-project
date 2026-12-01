// Sum of the numbers 1 to n.
func main(n) {
    var s = 0;
    var i = 1;
    while (i <= n) {
        s = s + i;
        i = i + 1;
    }
    print(s);
    return s;
}
