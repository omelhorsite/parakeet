#include "Engine.h"
#include "fasttext.h"
#include <sstream>
#include <unordered_set>
struct LanguageDetector {
    fasttext::FastText model;
    std::string label;
};

LanguageDetector *open_detector(const char *dir) {
    try {
        auto d = std::make_unique<LanguageDetector>();
        d->model.loadModel(std::string(dir) + "/lid.176.ftz");
        return d.release();
    } catch (...) {
        return nullptr;
    }
}
void close_detector(LanguageDetector *d) { delete d; }
const char *identify(LanguageDetector *d, const char *text, float *confidence) {
    try {
        std::istringstream input(std::string(text) + "\n");
        std::vector<std::pair<fasttext::real, std::string>> top;
        static const std::unordered_set<std::string> supported{
            "en", "es", "fr", "de", "bg", "hr", "cs", "da", "nl", "et", "fi", "el", "hu",
            "it", "lv", "lt", "mt", "pl", "pt", "ro", "sk", "sl", "sv", "ru", "uk"};
        if (!d->model.predictLine(input, top, 8, 0))
            return nullptr;
        for (auto &item : top) {
            d->label = item.second.substr(9);
            if (supported.count(d->label)) {
                *confidence = item.first;
                return d->label.c_str();
            }
        }
        return nullptr;
    } catch (...) {
        return nullptr;
    }
}
