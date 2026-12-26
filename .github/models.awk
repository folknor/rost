# Validate the whole manifest before CI writes any files. Some tests skip absent models.
BEGIN { FS = "\t" }
{ sub(/\r$/, "") }
$1 == "# role" { next }
NF != 6 || $1 !~ /^(mel|embedding|wake|vad|small|medium|large)$/ || roles[$1]++ ||
    $2 !~ /^(wake_word|vad|stt)\/[a-zA-Z0-9_-][a-zA-Z0-9_.-]*$/ || paths[$2]++ ||
    $3 !~ /^[1-9][0-9]*$/ || length($4) != 64 || $4 !~ /^[0-9a-f]+$/ ||
    $6 !~ /^https:\/\// || $6 ~ /\/main\// {
    print "Invalid model entry at line " NR
    exit 1
}
{
    bench = ($1 == "small" || $1 == "medium" || $1 == "vad")
    if (bench ? (length($5) != 32 || $5 !~ /^[0-9a-f]+$/) : $5 != "-") {
        print "Invalid benchmark hash for " $1
        exit 1
    }
    count++
}
END {
    if (count != 7) {
        print "Expected seven distinct models"
        exit 1
    }
}
