#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <vector>
using namespace std;

int main(int argc, char ** argv) {
    if (argc != 4) {
        return 2;
    }
    ifstream      ref(argv[1], ios::binary), test(argv[2], ios::binary), ids(argv[3]);
    vector<float> a(262144), b(a.size());
    for (int i = 0; i < 256; i++) {
        int id;
        if (!(ids >> id) || !ref.read((char *) a.data(), 1048576) || !test.read((char *) b.data(), 1048576)) {
            return 3;
        }
        auto   x = max_element(a.begin(), a.end()), y = max_element(b.begin(), b.end());
        double p = 0, q = 0, d = 0;
        int    above = 0;
        for (size_t j = 0; j < a.size(); j++) {
            if (!isfinite(a[j]) || !isfinite(b[j])) {
                return 4;
            }
            double u = double(a[j]) - *x, v = double(b[j]) - *y;
            p += exp(u);
            q += exp(v);
            d += exp(u) * (u - v);
            above += b[j] > b[x - a.begin()];
        }
        double kl = d / p + log(q / p), delta = log(q / p) + double(*y) - b.at(id) - *x + a.at(id);
        printf("%.15g %.15g %d %d\n", max(0., kl), delta, int(x - a.begin() == y - b.begin()), above < 5);
    }
}
