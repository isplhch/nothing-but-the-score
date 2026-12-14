package nbts;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileWriter;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.PrintWriter;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.Locale;

/** CSV writer + environment capture. Every experiment writes raw per-repetition samples. */
public final class Out implements AutoCloseable {
    private final PrintWriter w;

    public Out(String dir, String file, String header) throws IOException {
        new File(dir).mkdirs();
        w = new PrintWriter(new FileWriter(new File(dir, file), false));
        w.println(header);
        w.flush();
    }

    public void row(Object... cols) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < cols.length; i++) {
            if (i > 0) sb.append(',');
            Object c = cols[i];
            if (c instanceof Double || c instanceof Float) sb.append(String.format(Locale.ROOT, "%.6f", ((Number) c).doubleValue()));
            else {
                String v = c == null ? "" : c.toString();
                if (v.indexOf(',') >= 0 || v.indexOf('"') >= 0 || v.indexOf('\n') >= 0) v = '"' + v.replace("\"", "\"\"") + '"';
                sb.append(v);
            }
        }
        w.println(sb);
        w.flush();
    }

    @Override public void close() { w.close(); }

    public static double ms(long ns) { return ns / 1e6; }

    public static String cpuModel() {
        try {
            if (Files.exists(Paths.get("/proc/cpuinfo"))) {
                for (String l : Files.readAllLines(Paths.get("/proc/cpuinfo")))
                    if (l.startsWith("model name") || l.startsWith("Model") || l.startsWith("Hardware"))
                        return l.substring(l.indexOf(':') + 1).trim();
            }
            Process p = new ProcessBuilder("sysctl", "-n", "machdep.cpu.brand_string").redirectErrorStream(true).start();
            try (BufferedReader br = new BufferedReader(new InputStreamReader(p.getInputStream()))) {
                String l = br.readLine();
                if (l != null && !l.isEmpty()) return l.trim();
            }
        } catch (Exception ignored) { }
        return System.getProperty("os.arch");
    }

    public static void writeEnv(String dir, String tag) throws IOException {
        new File(dir).mkdirs();
        try (PrintWriter p = new PrintWriter(new FileWriter(new File(dir, "env_" + tag + ".json")))) {
            Runtime rt = Runtime.getRuntime();
            p.println("{");
            p.println("  \"cpu\": \"" + cpuModel().replace("\"", "'") + "\",");
            p.println("  \"logical_cores\": " + rt.availableProcessors() + ",");
            p.println("  \"max_heap_mb\": " + rt.maxMemory() / (1024 * 1024) + ",");
            p.println("  \"java\": \"" + System.getProperty("java.version") + " (" + System.getProperty("java.vm.name") + ")\",");
            p.println("  \"os\": \"" + System.getProperty("os.name") + " " + System.getProperty("os.version") + " " + System.getProperty("os.arch") + "\",");
            p.println("  \"library\": \"JPBC 2.0.0 (pure Java, PBC wrapper disabled)\",");
            p.println("  \"curve\": \"Type D MNT224 (params/d224.properties), embedding degree 6\",");
            p.println("  \"timestamp\": \"" + java.time.OffsetDateTime.now() + "\"");
            p.println("}");
        }
    }
}
