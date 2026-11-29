package org;

/*
 * Big Data Management 2026-2027 - Εργασία 1 - Ερώτημα 4 (Σημειακή αμοιβαία πληροφορία (PMI))
 * Ομάδα 8: Αίας Κωνσταντίνος Καρκάνης (ais26108), Σταυρούλα Πάρσαλη (ais26115)
 */

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.FileStatus;
import org.apache.hadoop.fs.FileSystem;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.Mapper;
import org.apache.hadoop.mapreduce.Reducer;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.input.FileSplit;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;

import java.io.BufferedReader;
import java.io.FileReader;
import java.io.IOException;
import java.net.URI;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;

public class Q4 {

    private static final int FIRST_WORDS    = 40;   // Πρώτες λέξεις κάθε γραμμής
    private static final int MIN_LENGTH     = 4;    // Ελάχιστο μήκος λέξης
    private static final int MIN_PAIR_COUNT = 10;   // Ελάχιστο count(x,y)
    private static final int TOP            = 20;   // Ζεύγη ανά αρχείο στο output

    // Σπάει τη γραμμή σε λέξεις (πεζά, a-z)
    private static List<String> tokenize(String line) {
        List<String> words = new ArrayList<>();
        for (String w : line.toLowerCase().split("[^a-z]+")) {                      // Μετατρέπει σε πεζά και κόβει σε κάθε μη-γράμμα
            if (!w.isEmpty()) {                                                        // Παραλείπει τα κενά κομμάτια
                words.add(w);
            }
        }
        return words;
    }

    // Πρώτες 40 λέξεις → μόνο ≥4 χαρακτήρων → διακριτές, ταξινομημένες
    private static Set<String> lineWords(String line) {
        List<String> tokens = tokenize(line);
        if (tokens.size() > FIRST_WORDS) {
            tokens = tokens.subList(0, FIRST_WORDS);
        }
        Set<String> words = new TreeSet<>();
        for (String w : tokens) {
            if (w.length() >= MIN_LENGTH) {
                words.add(w);
            }
        }
        return words;
    }

    // JOB 1: count(x) και N

    // Ανά γραμμή γράφει ("*", "pos:1") για το N και (λέξη, "pos:1") για κάθε λέξη
    public static class CountMapper extends Mapper<LongWritable, Text, Text, Text> {

        private String file;
        private final Text outValue = new Text();

        @Override
        protected void setup(Context context) {
            String name = ((FileSplit) context.getInputSplit()).getPath().getName();   // π.χ. "pos.txt"
            file = name.replace(".txt", "");
            outValue.set(file + ":1");
        }

        @Override
        protected void map(LongWritable key, Text line, Context context)
                throws IOException, InterruptedException {

            if (!file.equals("pos") && !file.equals("neg")) {          // Αγνοεί το sotu
                return;
            }

            context.write(new Text("*"), outValue);                     // Μετράει και τις κενές γραμμές

            for (String w : lineWords(line.toString())) {
                context.write(new Text(w), outValue);
            }
        }
    }

    // Αθροίζει τα values ανά αρχείο, π.χ. pos:1, pos:1 → pos:2 (χρησιμοποιείται και στα δύο jobs)
    public static class SumCombiner extends Reducer<Text, Text, Text, Text> {
        @Override
        protected void reduce(Text key, Iterable<Text> values, Context context)
                throws IOException, InterruptedException {

            Map<String, Integer> counts = new TreeMap<>();

            for (Text v : values) {
                String[] parts = v.toString().split(":");               // "pos:1" → ["pos", "1"]
                String file = parts[0];
                int n = Integer.parseInt(parts[1]);
                counts.merge(file, n, Integer::sum);
            }

            for (Map.Entry<String, Integer> e : counts.entrySet()) {
                context.write(key, new Text(e.getKey() + ":" + e.getValue()));
            }
        }
    }

    // Γράφει "λέξη  αρχείο  πλήθος". Λέξεις με count < 10 παραλείπονται (δεν μπορούν να έχουν count(x,y) ≥ 10)
    public static class CountReducer extends Reducer<Text, Text, Text, Text> {
        @Override
        protected void reduce(Text key, Iterable<Text> values, Context context)
                throws IOException, InterruptedException {

            Map<String, Integer> counts = new TreeMap<>();

            for (Text v : values) {
                String[] parts = v.toString().split(":");
                String file = parts[0];
                int n = Integer.parseInt(parts[1]);
                counts.merge(file, n, Integer::sum);
            }

            boolean isTotal = key.toString().equals("*");

            for (Map.Entry<String, Integer> e : counts.entrySet()) {
                if (isTotal || e.getValue() >= MIN_PAIR_COUNT) {         // Το N γράφεται πάντα
                    context.write(key, new Text(e.getKey() + "\t" + e.getValue()));
                }
            }
        }
    }

    // JOB 2: count(x,y) και PMI

    // Για κάθε ζεύγος λέξεων της γραμμής (x < y) γράφει ("x y", "pos:1")
    public static class PairMapper extends Mapper<LongWritable, Text, Text, Text> {

        private String file;
        private final Text outValue = new Text();

        @Override
        protected void setup(Context context) {
            String name = ((FileSplit) context.getInputSplit()).getPath().getName();
            file = name.replace(".txt", "");
            outValue.set(file + ":1");
        }

        @Override
        protected void map(LongWritable key, Text line, Context context)
                throws IOException, InterruptedException {

            if (!file.equals("pos") && !file.equals("neg")) {          // Αγνοεί το sotu
                return;
            }

            List<String> words = new ArrayList<>(lineWords(line.toString()));   // Ταξινομημένη λίστα

            for (int i = 0; i < words.size(); i++) {
                for (int j = i + 1; j < words.size(); j++) {            // j > i, άρα x < y
                    context.write(new Text(words.get(i) + " " + words.get(j)), outValue);
                }
            }
        }
    }

    // Υπολογίζει το PMI για ζεύγη με count(x,y) ≥ 10 και γράφει τα 20 καλύτερα ανά αρχείο
    // Τα count(x), count(y), N έρχονται από το Job 1 μέσω Distributed Cache
    public static class PmiReducer extends Reducer<Text, Text, Text, Text> {

        private static class Result {
            final String pair;
            final double pmi;
            final int count;

            Result(String pair, double pmi, int count) {
                this.pair = pair;
                this.pmi = pmi;
                this.count = count;
            }
        }

        private final Map<String, Integer> counts = new HashMap<>();           // "pos morning" → 27, "pos *" → N
        private final Map<String, List<Result>> results = new HashMap<>();     // "pos" → λίστα αποτελεσμάτων

        // Φορτώνει το output του Job 1 στη μνήμη
        @Override
        protected void setup(Context context) throws IOException {
            for (URI uri : context.getCacheFiles()) {
                String name = new Path(uri.getPath()).getName();                // π.χ. "part-r-00000"
                BufferedReader br = new BufferedReader(new FileReader(name));
                String l;
                while ((l = br.readLine()) != null) {                           // "morning\tpos\t27"
                    String[] parts = l.split("\t");
                    String word = parts[0];
                    String file = parts[1];
                    int n = Integer.parseInt(parts[2]);
                    counts.put(file + " " + word, n);
                }
                br.close();
            }
        }

        @Override
        protected void reduce(Text key, Iterable<Text> values, Context context)
                throws IOException, InterruptedException {

            Map<String, Integer> pairCounts = new TreeMap<>();                  // count(x,y) ανά αρχείο

            for (Text v : values) {
                String[] parts = v.toString().split(":");
                String file = parts[0];
                int n = Integer.parseInt(parts[1]);
                pairCounts.merge(file, n, Integer::sum);
            }

            String pair = key.toString();                                       // "forrest gump"
            String[] xy = pair.split(" ");
            String x = xy[0];
            String y = xy[1];

            for (Map.Entry<String, Integer> e : pairCounts.entrySet()) {
                String file = e.getKey();
                int cxy = e.getValue();

                if (cxy >= MIN_PAIR_COUNT) {
                    int cx = counts.get(file + " " + x);
                    int cy = counts.get(file + " " + y);
                    int n  = counts.get(file + " *");
                    double pmi = Math.log10((double) cxy * n / ((double) cx * cy));
                    results.computeIfAbsent(file, f -> new ArrayList<>())
                            .add(new Result(pair, pmi, cxy));
                }
            }
        }

        // Ταξινομεί και γράφει τα 20 καλύτερα, πρώτα για το pos και μετά για το neg
        @Override
        protected void cleanup(Context context) throws IOException, InterruptedException {
            for (String file : new String[] {"pos", "neg"}) {
                List<Result> list = results.getOrDefault(file, new ArrayList<>());

                list.sort((a, b) -> {
                    int c = Double.compare(b.pmi, a.pmi);                       // PMI φθίνον
                    return (c != 0) ? c : a.pair.compareTo(b.pair);             // Σε ισοβαθμία αλφαβητικά
                });

                for (int i = 0; i < Math.min(TOP, list.size()); i++) {
                    Result r = list.get(i);
                    context.write(new Text(file),
                            new Text(r.pair + "\t" + String.format("%.3f", r.pmi) + "\t" + r.count));
                }
            }
        }
    }

    // DRIVER: τρέχει το Job 1 και μετά το Job 2
    public static void main(String[] args) throws Exception {
        Path input  = new Path(args[0]);
        Path counts = new Path(args[1] + "_counts");                            // Output του Job 1
        Path output = new Path(args[1]);

        // Job 1
        Job job1 = Job.getInstance(new Configuration(), "q4-counts");
        job1.setJarByClass(Q4.class);
        job1.setMapperClass(CountMapper.class);
        job1.setCombinerClass(SumCombiner.class);
        job1.setReducerClass(CountReducer.class);
        job1.setOutputKeyClass(Text.class);
        job1.setOutputValueClass(Text.class);
        FileInputFormat.addInputPath(job1, input);
        FileOutputFormat.setOutputPath(job1, counts);
        if (!job1.waitForCompletion(true)) {
            System.exit(1);
        }

        // Job 2
        Job job2 = Job.getInstance(new Configuration(), "q4-pmi");
        job2.setJarByClass(Q4.class);
        job2.setMapperClass(PairMapper.class);
        job2.setCombinerClass(SumCombiner.class);
        job2.setReducerClass(PmiReducer.class);
        job2.setNumReduceTasks(1);                                              // Ένας reducer για σωστό top 20
        job2.setOutputKeyClass(Text.class);
        job2.setOutputValueClass(Text.class);

        FileSystem fs = FileSystem.get(job2.getConfiguration());
        for (FileStatus f : fs.globStatus(new Path(counts, "part-r-*"))) {      // Output του Job 1 ως side data
            job2.addCacheFile(f.getPath().toUri());
        }

        FileInputFormat.addInputPath(job2, input);
        FileOutputFormat.setOutputPath(job2, output);
        System.exit(job2.waitForCompletion(true) ? 0 : 1);
    }
}