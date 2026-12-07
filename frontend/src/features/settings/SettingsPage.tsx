import { Moon, Sun } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { useTheme } from "@/hooks/use-theme";

export function SettingsPage() {
  const { theme, toggleTheme } = useTheme();
  return (
    <div className="space-y-7"><header><p className="text-xs font-bold tracking-widest text-primary">ADMINISTRATION</p><h1 className="mt-2 text-2xl font-bold sm:text-[30px]">Settings</h1></header><Card className="max-w-3xl space-y-4 p-5"><div className="flex flex-wrap items-center justify-between gap-3"><div><h2 className="text-sm font-semibold">Appearance</h2><p className="mt-1 text-xs text-muted-foreground">Current theme: {theme}</p></div><Button onClick={toggleTheme} variant="outline">{theme === "dark" ? <Sun aria-hidden="true" /> : <Moon aria-hidden="true" />}Switch to {theme === "dark" ? "light" : "dark"}</Button></div><p className="border-t pt-4 text-sm text-muted-foreground">Server configuration is managed outside this interface. Authentication and authorization are not implemented.</p></Card></div>
  );
}